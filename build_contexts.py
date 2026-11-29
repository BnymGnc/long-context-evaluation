import csv
import html
import json
import re
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
FILLER = (
    " The workshop keeps spare screws, cords, and wooden samples. "
    "A notebook records shelf measurements and packing steps. "
    "The storage boxes are sorted by size, and the workbench is cleared after use. "
)
NEUTRAL = "The workshop contains spare packaging and an inventory notebook."
LENGTHS = (4096, 8192, 16384)
POSITIONS = {"beginning": 0.10, "middle": 0.50, "end": 0.90}

def normalized(text):
    return "".join(
        letter for letter in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(letter)
    )

def has_alias(text, aliases):
    return any(re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", normalized(text)) for a in aliases)

def extract_cards():
    selection = {
        2: (2, "Wilhelm Conrad Röntgen", ["Wilhelm Conrad Röntgen", "Wilhelm Röntgen", "Röntgen"]),
        17: (2, "Louis Mountbatten", ["Louis Mountbatten", "Lord Mountbatten", "Mountbatten"]),
        34: (0, "Pyotr Ilyich Tchaikovsky", ["Pyotr Ilyich Tchaikovsky", "Pyotr Tchaikovsky", "Tchaikovsky"]),
    }
    available = {}
    for file in ("nq_pilot_source.json", "nq_pilot_source_more.json"):
        payload = json.loads((ROOT.parent / file).read_bytes())
        available.update({d["row_idx"]: d["row"] for d in payload["rows"]})
    entries = []
    for row, (annotation, gold, aliases) in selection.items():
        item = available[row]
        tokens = item["document"]["tokens"]
        span = item["annotations"]["long_answer"][annotation]
        short = item["annotations"]["short_answers"][annotation]["text"]
        start, end = span["start_token"], span["end_token"]
        text = " ".join(token for token, is_html in zip(tokens["token"][start:end], tokens["is_html"][start:end]) if not is_html)
        text = re.sub(r"\s+([,.;:)])", r"\1", text)
        assert any(has_alias(answer, aliases) for answer in short)
        assert has_alias(text, aliases)
        entries.append({
            "source_dataset": "google-research-datasets/natural_questions",
            "source_split": "validation", "source_row": row,
            "question_id": item["id"], "question": item["question"]["text"],
            "source_title": item["document"]["title"],
            "source_url": html.unescape(item["document"]["url"]).replace("wikipedia.org//", "wikipedia.org/"),
            "annotated_answer": short, "gold": gold, "aliases": aliases,
            "evidence_token_span_in_source": [start, end], "evidence": text,
        })
    return entries

def build(cards, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    filler_ids = encode(FILLER * 600)
    def text_of(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)
    def context(content, total, fraction):
        block = encode("\n\n" + content + "\n\n")
        before = round(total * fraction - len(block) / 2)
        after = total - before - len(block)
        # Joins can change the BPE count, so verify the re-encoded text.
        for _ in range(12):
            ids = filler_ids[:before] + block + filler_ids[before:before + after]
            text = text_of(ids)
            actual = len(encode(text))
            if actual == total:
                break
            after += total - actual
        else:
            raise ValueError(f"Could not match {total} tokens at {fraction}")
        if content != NEUTRAL:
            char_start = text.index(content)
            midpoint = (len(encode(text[:char_start])) + len(encode(content)) / 2) / total
            assert abs(midpoint - fraction) < 0.005
        else:
            midpoint = None
        return text, midpoint
    for card in cards:
        def row(label, text, planned=None, midpoint=None, evidence=False):
            count = len(encode(text))
            assert planned is None or count == planned
            assert has_alias(text, card["aliases"]) == evidence
            return {
                "question_id": card["question_id"], "question": card["question"],
                "condition": label, "context_tokens": count, "target_tokens": planned,
                "evidence_midpoint_fraction": midpoint, "evidence_present": evidence,
                "context": text, "pilot_status": "synthetic-filler structural smoke test",
            }
        for length in LENGTHS:
            for name, fraction in POSITIONS.items():
                text, midpoint = context(card["evidence"], length, fraction)
                yield row(name, text, length, midpoint, True)
            text, _ = context(NEUTRAL, length, 0.5)
            yield row("no_evidence", text, length)
        yield row("evidence_only", card["evidence"], evidence=True)
        yield row("empty_context", "")

if __name__ == "__main__":
    path = ROOT / "pilot_cards.json"
    cards = json.loads(path.read_text(encoding="utf-8")) if path.exists() else extract_cards()
    path.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer_path = ROOT / "tokenizer.json"
    if not tokenizer_path.exists():
        tokenizer_path = ROOT.parent / "l06_qwen_tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = list(build(cards, tokenizer))
    assert len(rows) == 14 * len(cards)
    with (ROOT / "smoke_contexts.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_columns = (
        "question_id", "condition", "context_tokens", "target_tokens",
        "evidence_midpoint_fraction", "evidence_present",
    )
    with (ROOT / "smoke_manifest.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=manifest_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(cards)} source-linked cards; {len(rows)} checked contexts and manifest entries.")
