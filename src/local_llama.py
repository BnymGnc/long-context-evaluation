from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

PROMPT = "Answer briefly using only the context. If it lacks enough evidence, write INSUFFICIENT_CONTEXT."
BASE_URL = "http://127.0.0.1:18479"
CONDITIONS = (
    ("evidence_only", None),
    ("no_evidence", 4096),
    ("empty_context", None),
    ("middle", 16384),
)

def request_json(path, payload=None, timeout=10):
    if payload is None:
        req = Request(BASE_URL + path)
    else:
        req = Request(BASE_URL + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)

def wait_until_ready(server):
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited with code {server.returncode}; see server.log")
        try:
            if request_json("/health", timeout=2).get("status") == "ok":
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.4)
    raise TimeoutError("Local model did not load within 100 seconds")

def read_gpu_memory():
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, creationflags=flags, timeout=3,
    )
    return int(output.splitlines()[0].strip())

def sample_gpu(stop, samples):
    while not stop.is_set():
        try:
            samples.append(read_gpu_memory())
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(0.35)

def run_one(row):
    context = row["context"]
    instruction = row.get("instruction", PROMPT)
    message = f"{instruction}\n\nContext:\n{context}\n\nQuestion: {row['question']}\nAnswer:"
    stop = Event()
    samples = []
    monitor = Thread(target=sample_gpu, args=(stop, samples), daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        reply = request_json("/v1/chat/completions", {
            "model": "qwen-local-pilot",
            "messages": [{"role": "user", "content": message}],
            "temperature": 0, "max_tokens": 64, "seed": 17, "cache_prompt": False,
        }, timeout=110)
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        monitor.join(timeout=4)
    choice = reply["choices"][0]
    result = {
        "question_id": row["question_id"], "condition": row["condition"],
        "context_tokens": row["context_tokens"], "target_tokens": row["target_tokens"],
        "evidence_present": row["evidence_present"], "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"),
        "completion_tokens": reply.get("usage", {}).get("completion_tokens"),
        "response": choice["message"]["content"], "finish_reason": choice.get("finish_reason"),
        "latency_s": round(elapsed, 3), "peak_nvidia_memory_mib_sampled": max(samples, default=None),
        "gpu_samples": len(samples),
        "timings": reply.get("timings", {}),
    }
    for field in ("context_id", "prompt_id"):
        if field in row:
            result[field] = row[field]
    return result

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--all", action="store_true", help="Run every row in the context file")
    parser.add_argument("--model-repo", default="Qwen/Qwen2.5-7B-Instruct-GGUF")
    parser.add_argument("--model-revision", default="bb5d59e06d9551d752d08b292a50eb208b07ab1f")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.contexts.read_text(encoding="utf-8").splitlines()]
    if not rows:
        parser.error("The context file is empty.")
    selected = rows
    if not args.all:
        question = rows[0]["question_id"]
        selected = [next(row for row in rows if row["question_id"] == question and
                         (row["condition"], row["target_tokens"]) == pair) for pair in CONDITIONS]
    command = [str(args.server.resolve()), "-m", str(args.model.resolve()),
               "--host", "127.0.0.1", "--port", "18479", "--ctx-size", "16896",
               "--parallel", "1", "--device", args.device, "--n-gpu-layers", "99",
               "--no-webui", "--cache-reuse", "0", "--alias", "qwen-local-pilot"]
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "runtime_release": "llama.cpp b12844", "backend": args.device,
        "precision": "Q4_K_M", "prompt": PROMPT, "context_size": 16896,
        "contexts_sha256": hashlib.sha256(args.contexts.read_bytes()).hexdigest(),
        "input_rows": len(selected),
        "question_count": len({row["question_id"] for row in selected}),
        "notes": "Pilot execution; GPU memory is device-wide and sampled.",
    }
    if any("prompt_id" in row for row in selected):
        metadata["prompt"] = "See prompts by ID"
        metadata["prompts"] = {row["prompt_id"]: row["instruction"] for row in selected}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
    with (args.output / "server.log").open("w", encoding="utf-8") as log:
        start = time.perf_counter()
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        try:
            wait_until_ready(server)
            startup_s = round(time.perf_counter() - start, 3)
            (args.output / "run_metadata.json").write_text(
                json.dumps({**metadata, "startup_s": startup_s}, indent=2), encoding="utf-8")
            with (args.output / "responses.jsonl").open("w",encoding="utf-8",buffering=1) as output:
                for row in selected:
                    result = run_one(row)
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    print(json.dumps(result, ensure_ascii=False), flush=True)
            elapsed_s = round(time.perf_counter() - start, 3)
            metadata.update(startup_s=startup_s, total_elapsed_s=elapsed_s, completed_rows=len(selected))
            (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

if __name__ == "__main__":
    main()
