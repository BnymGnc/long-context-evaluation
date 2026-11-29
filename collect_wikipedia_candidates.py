import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlencode

from build_contexts import has_alias, normalized

TOPICS = {
    "-3290814144789249484": ("Nobel Committee for Physics", "Nobel Prize in Chemistry", "Swedish Academy"),
    "3221262508309669486": ("Indian Independence Act 1947", "Dominion of India", "Constitution of India"),
    "8199559637713501129": ("Classical ballet", "Ballet", "Mariinsky Theatre"),
}
API = "https://en.wikipedia.org/w/api.php"

class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.buffer = None

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.buffer = []

    def handle_data(self, data):
        if self.buffer is not None:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "p" and self.buffer is not None:
            value = " ".join(re.sub(r"\[\d+\]", "", "".join(self.buffer)).split())
            self.items.append(value)
            self.buffer = None

def query(**params):
    url = API + "?" + urlencode({"format": "json", "formatversion": 2, **params})
    time.sleep(1.5)
    command = ["curl", "-fsSL", "--retry", "2", "--retry-delay", "5", "--max-time", "20",
               "-A", "CapstoneLongContextPilot/1.0 (dataset preparation)", url]
    result = json.loads(subprocess.check_output(command))
    if "error" in result:
        raise RuntimeError(result["error"]["info"])
    return result

def extract(title):
    record, = query(action="query", prop="revisions", titles=title, redirects=1,
                    rvstart="2023-11-01T00:00:00Z", rvlimit=1, rvprop="ids|timestamp")["query"]["pages"]
    revision, = record["revisions"]
    response = query(action="parse", oldid=revision["revid"], prop="text")["parse"]
    parser = Paragraphs()
    parser.feed(response["text"])
    return revision, parser.items

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=Path, default=Path("pilot_cards.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    cards = json.loads(args.cards.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else []
    completed = {(entry["question_id"], entry["title"]) for entry in report}
    for card in cards:
        for title in TOPICS.get(card["question_id"], ()):
            if (card["question_id"], title) in completed:
                continue
            revision, paragraphs = extract(title)
            eligible = [p for p in paragraphs if len(p.split()) >= 20]
            accepted = []
            rejected = 0
            for passage in eligible:
                text = normalized(passage)
                gold_text = normalized(card["evidence"])
                if has_alias(passage, card["aliases"]) or text in gold_text or gold_text in text:
                    rejected += 1
                else:
                    accepted.append(passage)
            report.append({
                "question_id": card["question_id"], "title": title,
                "revision": revision["revid"], "timestamp": revision["timestamp"],
                "url": f"https://en.wikipedia.org/w/index.php?oldid={revision['revid']}",
                "screened": len(eligible), "rejected_lexical_or_exact_overlap": rejected,
                "candidates_pending_semantic_review": accepted,
            })
            print(title, len(eligible), rejected, len(accepted), flush=True)
            staged = args.output.with_suffix(".tmp")
            staged.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            staged.replace(args.output)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        sources = []
        for entry in report:
            source = entry.copy()
            source["candidates_pending_semantic_review"] = len(source["candidates_pending_semantic_review"])
            sources.append(source)
        summary = {
            "source": "English Wikipedia revisions via MediaWiki API",
            "scope": "Paragraphs of at least 20 words; normalized aliases and full evidence-passage overlap",
            "sources": sources,
            "totals": {
                key: sum(source[key] for source in sources)
                for key in ("screened", "rejected_lexical_or_exact_overlap", "candidates_pending_semantic_review")
            },
        }
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
