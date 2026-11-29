import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
import time

from common import ROOT
from collect_pilot10_passages import WORK, write_json
from pilot_gpu_slot import gpu_slot
from local_llama import PROMPT, read_gpu_memory, request_json, sample_gpu, wait_until_ready

CHECKPOINTS = {
    "mistral": {
        "base_repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "proposal_revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "gguf_repo": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "gguf_revision": "61fd4167fff3ab01ee1cfe0da183fa27a944db48",
        "sha256": "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
        "filename": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
    },
    "phi": {
        "base_repo": "microsoft/Phi-3.5-mini-instruct",
        "proposal_revision": "2fe192450127e6a83f7441aef6e3ca586c338b77",
        "gguf_repo": "bartowski/Phi-3.5-mini-instruct-GGUF",
        "gguf_revision": "b1693692c4758ac83f0d0e65aff9b4f945f29941",
        "sha256": "e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5",
        "filename": "Phi-3.5-mini-instruct-Q4_K_M.gguf",
    },
}
NATIVE_TARGET = 16384
JUDGE_INSTRUCTION = (
    'Evaluate the candidate answer using the question, context and reference answer. '
    'Return one JSON object with three boolean fields: factual_correctness, textual_support, and abstention. '
    'Factual correctness means it identifies the reference answer. Textual support means the context '
    'entails the answer to this question. Abstention means the candidate declines to answer.'
)


def token_count(text):
    return len(request_json("/tokenize", {"content": text, "add_special": False})["tokens"])


def long_context(pool, evidence):
    passages = "\n\n".join(item["text"] for item in pool["passages"])
    center = passages.find("\n\n", len(passages) // 2)
    text = passages[:center] + "\n\n" + evidence + "\n\n" + passages[center:]
    if token_count(text) < NATIVE_TARGET:
        raise ValueError("Insufficient text for the native tokenizer")
    lower, upper = 0, len(text)
    while lower < upper:
        middle = (lower + upper) // 2
        if token_count(text[:middle]) < NATIVE_TARGET:
            lower = middle + 1
        else:
            upper = middle
    for end in range(max(0, lower - 8), min(len(text), lower + 9)):
        prefix = text[:end]
        if token_count(prefix) == NATIVE_TARGET and evidence in prefix:
            return prefix
    raise ValueError("Could not prepare an exact 16K native context with evidence")


def evaluate(model, size, context, card):
    if model == "mistral":
        request = f"{PROMPT}\n\nContext:\n{context}\n\nQuestion: {card['question']}\nAnswer:"
        limit = 64
    else:
        request = (f"{JUDGE_INSTRUCTION}\n\nContext:\n{context}\n\nQuestion: {card['question']}\n"
                   f"Reference answer: {card['gold']}\nCandidate answer: {card['gold']}")
        limit = 96
    messages = [{"role": "user", "content": request}]
    context_tokens = token_count(context)
    rendered = request_json("/apply-template", {"messages": messages})["prompt"]
    rendered_tokens = token_count(rendered)
    if rendered_tokens + limit + 8 > 18432:
        raise ValueError(f"Prompt is too long for the runtime: {rendered_tokens}")
    stop = Event()
    samples = []
    monitor = Thread(target=sample_gpu, args=(stop, samples), daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        result = request_json("/v1/chat/completions", {
            "model": model, "messages": messages, "temperature": 0, "seed": 17,
            "max_tokens": limit, "cache_prompt": False,
        }, timeout=150)
    finally:
        latency = time.perf_counter() - started
        stop.set()
        monitor.join(timeout=4)
    output = result["choices"][0]
    usage = result["usage"]
    if abs(usage["prompt_tokens"] - rendered_tokens) > 2:
        raise ValueError(f"Rendered/server token count mismatch: {rendered_tokens}/{usage['prompt_tokens']}")
    text = output["message"]["content"]
    judged = None
    if model == "phi":
        try:
            judged = json.loads(text.strip())
        except (AttributeError, ValueError):
            pass
    return {
        "model": model, "case": size, "question_id": card["question_id"],
        "native_context_tokens": context_tokens, "rendered_prompt_tokens": rendered_tokens,
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
        "peak_device_memory_mib_sampled": max(samples, default=None), "gpu_samples": len(samples),
        "latency_s": round(latency, 3), "finish_reason": output["finish_reason"],
        "response": text, "judge_json": judged, "timings": result.get("timings", {}),
        "context_sha256": hashlib.sha256(context.encode()).hexdigest(), "request_sha256": hashlib.sha256(request.encode()).hexdigest(),
    }


def benchmark(args):
    details = CHECKPOINTS[args.model]
    weight = args.weights or (ROOT / "local/models" / details["filename"])
    with weight.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != details["sha256"]:
            raise ValueError("Weights do not match pinned GGUF SHA-256")
    card = json.loads((WORK / "pilot_cards.json").read_bytes())[0]
    pool = json.loads((WORK / f"pool_{card['source_row']}.json").read_bytes())
    out = args.output or (WORK / f"hardware_{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    server = ROOT / "local/llama/llama-server.exe"
    command = [str(server), "-m", str(weight), "--host", "127.0.0.1", "--port", "18479",
               "--ctx-size", "18432", "--parallel", "1", "--device", args.device,
               "--n-gpu-layers", "99", "--no-webui", "--cache-reuse", "0",
               "--no-context-shift", "--alias", args.model]
    started_at = datetime.now(timezone.utc).isoformat()
    baseline = read_gpu_memory()
    with (out / "server.log").open("w", encoding="utf-8") as log:
        started = time.perf_counter()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            wait_until_ready(process)
            startup = time.perf_counter() - started
            rows = []
            with (out / "responses.jsonl").open("w", encoding="utf-8") as stream:
                for name in ("short", "16K"):
                    context = card["evidence"] if name == "short" else long_context(pool, card["evidence"])
                    row = evaluate(args.model, name, context, card)
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    log = (out / "server.log").read_text(encoding="utf-8")
    truncations = re.findall(r"\btruncated = ([01])\b", log)
    if truncations != ["0", "0"]:
        raise ValueError(f"Native llama.cpp input-truncation check did not pass: {truncations}")
    hardware = re.findall(r"offloaded \d+/\d+ layers to GPU|Vulkan\d+.{0,100}RTX.{0,55}", log)
    write_json(out / "summary.json", {
        **details, "started_at_utc": started_at, "runtime": "llama.cpp b12844", "device": args.device,
        "precision": "Q4_K_M", "context_window": 18432, "baseline_memory_mib_sampled": baseline,
        "startup_s": round(startup, 3), "no_input_truncations": True, "device_log": hardware, "cases": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CHECKPOINTS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="Vulkan1")
    with gpu_slot():
        benchmark(parser.parse_args())
