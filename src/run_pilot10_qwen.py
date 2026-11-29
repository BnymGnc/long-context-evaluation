import json
import re
from statistics import median

from common import ROOT, read_jsonl
from collect_pilot10_passages import WORK, write_json
from pilot_gpu_slot import gpu_slot
from local_llama import main as run_model

COMPARISON_ROWS = {2, 17, 34}
OUT = WORK / "qwen7b_pilot"


def prepare():
    contexts = {row["context_id"]: row for row in read_jsonl(WORK / "contexts.jsonl")}
    requests = []
    for request in read_jsonl(WORK / "prompt_requests.jsonl"):
        context = contexts[request["context_id"]]
        if request["prompt_id"] == "P1" or context["source_row"] in COMPARISON_ROWS:
            requests.append({**context, **request})
    if len(requests) != 224 or len({(r["context_id"], r["prompt_id"]) for r in requests}) != 224:
        raise ValueError("The protocol expects 140 P1, 42 P2 and 42 P3 requests")
    path = OUT / "inputs.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in sorted(requests, key=lambda row: row["prompt_id"]):
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def summarize():
    requests = read_jsonl(OUT / "inputs.jsonl")
    responses = read_jsonl(OUT / "responses.jsonl")
    keys = ("context_id", "prompt_id", "context_tokens", "evidence_present")
    if len(requests) != len(responses) or any(
        any(a[field] != b[field] for field in keys) for a, b in zip(requests, responses)
    ):
        raise ValueError("Generated results do not match the planned inputs")
    release_flags = re.findall(r"\btruncated = ([01])\b", (OUT / "server.log").read_text(encoding="utf-8"))
    if len(release_flags) != len(responses):
        raise ValueError("Server release logs do not cover all results")
    groups = {}
    for prompt in ("P1", "P2", "P3"):
        rows = [row for row in responses if row["prompt_id"] == prompt]
        groups[prompt] = {
            "responses": len(rows),
            "median_latency_s": median(row["latency_s"] for row in rows),
            "output_limits": sum(row["finish_reason"] == "length" for row in rows),
        }
    write_json(OUT / "summary.json", {
        "scope": "Qwen engineering pilot. Independent semantic review of the contexts is pending.",
        "requests": len(responses), "inputs_truncated": release_flags.count("1"),
        "peak_device_memory_mib_sampled": max(row["peak_nvidia_memory_mib_sampled"] or 0 for row in responses),
        "per_prompt": groups,
    })


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = prepare()
    with gpu_slot():
        run_model([
            "--server", str(ROOT / "local/llama/llama-server.exe"),
            "--model", str(ROOT / "local/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"),
            "--contexts", str(inputs), "--output", str(OUT), "--device", "Vulkan1", "--all",
        ])
    summarize()
