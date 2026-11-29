from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import median

from _paths import ROOT
from common import DATA, SMOKE_DATA, has_alias

run = ROOT / "local/qwen7b_pilot42"
output = ROOT / "results/qwen7b_pilot42"
output.mkdir(parents=True, exist_ok=True)
def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
cards = {item["question_id"]: item for item in json.loads((DATA / "pilot_cards.json").read_bytes())}
contexts = jsonl((SMOKE_DATA / "smoke_contexts.jsonl"))
responses = jsonl(run / "responses.jsonl")
meta = json.loads((run / "run_metadata.json").read_bytes())
server_log = (run / "server.log").read_text(encoding="utf-8")
assert len(contexts) == len(responses) == meta["completed_rows"] == 42
assert hashlib.sha256((SMOKE_DATA / "smoke_contexts.jsonl").read_bytes()).hexdigest() == meta["contexts_sha256"]
assert re.findall(r"\btruncated = ([01])\b", server_log) == ["0"] * 42
counts = defaultdict(Counter)
labels = []
for row, context in zip(responses, contexts):
    fields = ("question_id", "condition", "context_tokens", "target_tokens", "evidence_present")
    assert all(row[key] == context[key] for key in fields)
    assert row["prompt_tokens"] >= row["context_tokens"]
    aliases = cards[row["question_id"]]["aliases"]
    text = row["response"].strip()
    if row["finish_reason"] == "length":
        label = "output_limit"
    elif text.rstrip(".").upper() == "INSUFFICIENT_CONTEXT":
        label = "explicit_abstention"
    elif has_alias(text, aliases):
        label = "answer_alias_match"
    else:
        label = "other_output"
    counts["evidence_present" if row["evidence_present"] else "evidence_absent"][label] += 1
    labels.append({**{k: row[k] for k in fields}, "label": label, "finish_reason": row["finish_reason"]})
with (output / "labels.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(labels[0]))
    writer.writeheader()
    writer.writerows(labels)

summary = {
    "model": meta["model_repo"], "revision": meta["model_revision"],
    "precision": meta["precision"], "questions": len(cards), "requests": len(responses),
    "input_truncations": 0, "counts": dict(counts),
    "min_request_s": min(r["latency_s"] for r in responses),
    "median_request_s": median(r["latency_s"] for r in responses),
    "max_request_s": max(r["latency_s"] for r in responses),
    "startup_s": meta["startup_s"], "total_elapsed_s": meta["total_elapsed_s"],
    "peak_device_memory_mib_sampled": max(r["peak_nvidia_memory_mib_sampled"] or 0 for r in responses),
    "scope": "Three questions, one prompt, repetitive synthetic filler; lexical labels with an output-limit category.",
}
for name in ("responses.jsonl", "run_metadata.json"):
    shutil.copyfile(run / name, output / name)
(output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
