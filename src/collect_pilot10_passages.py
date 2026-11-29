import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode

from tokenizers import Tokenizer

from common import DATA, ROOT, Paragraphs, has_alias, normalized
from nobel_clues import ANSWER_VARIANTS, CLUES, NAME_CLUES

TOPICS = {
    2: ("Nobel Committee for Physics", "Nobel Prize in Chemistry", "Swedish Academy",
        "Nobel Prize", "Nobel Prize in Physics", "Nobel Foundation", "Royal Swedish Academy of Sciences",
        "Alfred Nobel", "Nobel Prize in Literature", "Nobel Peace Prize", "Nobel Prize in Physiology or Medicine",
        "Nobel Prize in Physics laureates", "List of Nobel laureates in Chemistry", "Physical Society"),
    17: ("Indian Independence Act 1947", "Dominion of India", "Constitution of India",
         "Indian independence movement", "Partition of India", "British Raj",
         "History of India (1947–present)", "Constituent Assembly of India", "Transfer of power in India"),
    34: ("Classical ballet", "Ballet", "Mariinsky Theatre", "History of ballet", "Ballet technique",
         "Ballet (music)", "Russian ballet", "Ballets Russes", "Marius Petipa",
         "Royal Ballet", "Paris Opera Ballet", "Ballet dancer", "Pointe technique", "Glossary of ballet"),
    4: ("Deadpool (film)", "Deadpool", "Deadpool & Wolverine", "X-Men (film series)",
        "List of films based on Marvel Comics publications", "Ryan Reynolds", "20th Century Studios",
        "Marvel Entertainment", "Marvel Comics", "X-Men", "Marvel Studios"),
    19: ("Blood transfusion", "Transfusion medicine", "ABO blood group system", "Blood type",
         "Blood donation", "Blood bank", "Blood compatibility testing", "Rh blood group system",
         "Transfusion-related acute lung injury", "Blood product", "Fresh frozen plasma", "Platelet transfusion"),
    38: ("Dragon Ball (manga)", "Dragon Ball", "Dragon Ball (TV series)", "Dragon Ball GT",
         "Dragon Ball Super", "Akira Toriyama", "Toei Animation", "List of Dragon Ball characters",
         "Goku", "Vegeta", "Dragon Ball Z Kai", "List of Dragon Ball films"),
    55: ("Biliary tract", "Bile", "Digestive system", "Human digestive system", "Liver",
         "Small intestine", "Duodenum", "Common bile duct", "Gallstone", "Digestion",
         "Cholecystokinin", "Pancreas", "Enterohepatic circulation"),
    59: ("Confederation of African Football", "Africa Cup of Nations", "CAF Awards",
         "CAF Champions League", "Football in Africa", "2015 Africa Cup of Nations",
         "Ivory Coast national football team", "2014 FIFA World Cup", "2014 CAF Champions League",
         "CAF Confederation Cup", "African Nations Championship", "Africa Cup of Nations records and statistics"),
    63: ("Fundamental rights in India", "Constitution of India", "Constitutional amendment in India",
         "Constituent Assembly of India", "Supreme Court of India", "Directive Principles",
         "Indian constitutional law", "Kesavananda Bharati v. State of Kerala",
         "Preamble to the Constitution of India", "Emergency provisions of the Constitution of India"),
    69: ("The Outsiders (film)", "S. E. Hinton", "Greasers (subculture)", "Rumble Fish", "That Was Then, This Is Now",
         "Young adult fiction", "Coming-of-age story", "Francis Ford Coppola", "Matt Dillon",
         "Coming-of-age film", "American Zoetrope", "Brat Pack", "Rebel Without a Cause",
         "The Wild One", "Youth subculture", "Juvenile delinquency", "The Outsiders (novel)",
         "Rockabilly", "Mods and rockers", "Rockers (subculture)", "Youth culture", "Young adult literature"),
}
POLICY = {
    2: (ANSWER_VARIANTS + NAME_CLUES, tuple(CLUES.values())),
    17: (("earl of burma", "dickie mountbatten", "last viceroy"),
         (r"\bdickie\b", r"\b(?:first governor.general|last viceroy)\b",)),
    34: (("chaikovsky", "tchaikovski", "tschaikowsky", "peter ilyich"),
         (r"\b(?:swan lake|the sleeping beauty|the nutcracker)\b",)),
    4: (("18 may 2018", "may 18", "18 may", "2018-05-18"),
        (r"\bdeadpool\s*(?:2|ii|two)\b", r"\bmay.{0,14}2018\b")),
    19: (("hemolysis", "haemolysis", "red cell lysis"),
         (r"(?i)(?:lyse|lys(?:is|ed)|destruc|destroy|break\s?down|ha?emoly[sz]).{0,110}(?:red cells?|red blood cells?|erythrocytes?|donor cells?)|(?:red cells?|red blood cells?|erythrocytes?|donor cells?).{0,110}(?:lyse|lys(?:is|ed)|destruc|destroy|break\s?down|ha?emoly[sz])",
          r"\b(?:acute h[ae]+molytic|abo incompatibility|incompatible blood|complement-mediated)\b")),
    38: (("two hundred ninety-one", "two hundred and ninety-one"),
         (r"\b(?:291|2[ ,.]*9[ ,.]*1)\b", r"\b(?:last|final|total|all)\s+(?:of the\s+)?(?:\d{2,3}\s+)?episodes\b")),
    55: (("under the liver", "below the liver", "inferior to the liver", "right upper quadrant", "gallbladder fossa"),
         (r"\b(?:gall\s?bladder|cholecyst\w*)\b.{0,200}\b(?:liver|hepatic|under|below|fossa|inferior|underside|attached|adjacent)\b|\b(?:liver|hepatic|under|below|fossa|inferior|underside|attached|adjacent)\b.{0,200}\b(?:gall\s?bladder|cholecyst\w*)\b",)),
    59: (("gnere yaya", "gnégnéri yaya", "yaya"),
         (r"\b(?:four|4)\b.{0,50}\bconsecutive\b.{0,60}\bafrican\b", r"\bafrican player of the year\b.{0,80}\b2014\b",)),
    63: (("article 300a", "right to property", "right of property", "44th amendment", "forty-fourth amendment"),
         (r"\b(?:300\s*[-–]?\s*a|right(?:s)?\s+(?:to|over)\s+(?:private\s+)?(?:property|land))\b",)),
    69: (("oklahoma", "tulsa county", "t-town"), (r"\b(?:osage county|broken arrow|green country|oil capital of the world)\b",)),
}
CAPACITY = 16500
WORK = ROOT / "local/wikipedia_pilot10"

def clues(text, card):
    row = card["source_row"]
    extras, patterns = POLICY[row]
    evidence = normalized(card["evidence"])
    plain = normalized(text)
    hits = [alias for alias in (*card["aliases"], *extras) if has_alias(text, (alias,))]
    hits.extend(m.group() for pattern in patterns for m in re.finditer(pattern, plain))
    if evidence in plain or (len(plain) >= 80 and plain in evidence):
        hits.append("annotated evidence overlap")
    return sorted(set(hits))

def write_json(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    staged.replace(path)

def fetch_html(**params):
    url = "https://en.wikipedia.org/w/index.php?" + urlencode(params)
    command = ["curl.exe", "-fLsS", "--connect-timeout", "8", "--max-time", "18", url]
    return url, subprocess.check_output(command).decode("utf-8")

def parse_article(raw, title):
    article = re.search(r'<div[^>]*class="[^"]*\bmw-parser-output\b[^"]*"[^>]*>', raw)
    if not article:
        raise ValueError(f"No article content for {title}")
    reader = Paragraphs()
    reader.feed(raw[article.end():].split('<div class="printfooter"', 1)[0])
    return reader.items

def dated_article(title):
    page = title.replace(" ", "_")
    _, history = fetch_html(title=page, action="history", offset="20231101000000", limit=1)
    match = re.search(r'<li\s+data-mw-revid="(\d+)"\s+data-mw-ts="(\d{14})"', history)
    if not match:
        raise ValueError(f"No dated revision for {title}")
    revision, timestamp = match.groups()
    if timestamp > "20231101000000":
        raise ValueError(f"History date is later than cutoff for {title}")
    url, raw = fetch_html(title=page, oldid=revision)
    if not re.search(rf'"wgRevisionId":{revision}(?!\d)', raw):
        raise ValueError(f"Revision mismatch for {title}")
    return revision, datetime.strptime(timestamp, "%Y%m%d%H%M%S").isoformat()+"Z", url, raw

def live_article(title):
    slug = quote(title.replace(" ", "_"), safe="_(),")
    url = f"https://en.wikipedia.org/wiki/{slug}"
    raw = subprocess.check_output(["curl.exe","-fLsS","--max-time","40",url]).decode("utf-8")
    match = re.search(r'"wgRevisionId":(\d+)', raw)
    if not match:
        raise ValueError(f"No version identifier for {title}")
    revision = match[1]
    return revision, None, f"https://en.wikipedia.org/w/index.php?oldid={revision}", raw

def source_data(title, fallback_rows=False):
    cache = WORK / "sources" / (re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower() + ".json")
    if cache.exists():
        return json.loads(cache.read_bytes())
    if fallback_rows:
        revision, timestamp, url, raw = live_article(title)
    else:
        revision, timestamp, url, raw = dated_article(title)
    source = {"title": title, "revision": int(revision), "timestamp": timestamp,
              "url": url, "passages": parse_article(raw, title)}
    write_json(cache, source)
    return source

def pool_for(card, fallback_rows=False):
    row = card["source_row"]
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    seen, used_revisions = set(), set()
    included, rejected, sources, failures = [], [], [], []
    token_count = 0
    for title in TOPICS[row]:
        if token_count >= CAPACITY:
            break
        try:
            source = source_data(title, fallback_rows)
        except (subprocess.SubprocessError, RuntimeError, KeyError, ValueError) as exc:
            failures.append({"title": title, "error": str(exc)})
            continue
        if source["revision"] in used_revisions:
            continue
        used_revisions.add(source["revision"])
        info = {key: value for key, value in source.items() if key != "passages"}
        sources.append(info)
        for index, passage in enumerate(source["passages"], 1):
            text = re.sub(r"\(\s*Template:Lang-[\w-]+\s*\)|\[\s*citation needed\s*\]", "", passage)
            text = re.sub(r"\s+([,.;:])", r"\1", " ".join(text.split()))
            plain = normalized(text)
            if len(text.split()) < 20 or plain in seen:
                continue
            seen.add(plain)
            hits = clues(text, card)
            if hits:
                rejected.append({"revision": source["revision"], "paragraph": index, "hits": hits})
                continue
            included.append({"revision": source["revision"], "paragraph": index, "text": text})
        combined = "\n\n".join(item["text"] for item in included)
        token_count = len(tokenizer.encode(combined, add_special_tokens=False).ids)
    write_json(WORK / f"pool_{row}.json", {
        "question_id": card["question_id"], "source_row": row, "tokens": token_count,
        "sources": sources, "failed_sources": failures, "rejected": rejected, "passages": included,
    })
    print(row, token_count, len(included), "kept", len(rejected), "rejected", len(failures), "source errors", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=Path, default=DATA / "pilot_cards.json")
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--use-current-for-uncached", action="store_true")
    args = parser.parse_args()
    (WORK / "sources").mkdir(parents=True, exist_ok=True)
    cards = json.loads(args.cards.read_bytes())
    selected = [card for card in cards if not args.rows or card["source_row"] in args.rows]
    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(lambda card: pool_for(card, args.use_current_for_uncached), selected))
