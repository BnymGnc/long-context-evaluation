import csv
import json
import re

from tokenizers import Tokenizer

from common import DATA, LENGTHS, POSITIONS, ROOT, has_alias
from collect_pilot10_passages import CAPACITY, WORK, clues, write_json
from local_llama import PROMPT

PROMPTS = {
    "P1": PROMPT,
    "P2": "Give a short answer the passage supports. If you cannot find enough evidence, reply INSUFFICIENT_CONTEXT.",
    "P3": "Use the passage as your only source. Give the shortest supported answer or output INSUFFICIENT_CONTEXT if the evidence is insufficient.",
}


def contexts_for(card, pool, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def fit(text, target):
        offsets = encode(text).offsets
        stop = offsets[target - 1][1]
        for step in range(128):
            for end in {stop - step, stop + step}:
                if len(encode(text[:end]).ids) == target:
                    return text[:end]
        raise ValueError(f"No exact {target} token prefix for row {card['source_row']}")

    evidence = card["evidence"]
    background = "\n\n".join(item["text"] for item in pool["passages"])
    encoded = encode(background)
    if len(encoded.ids) < CAPACITY:
        raise ValueError(f"Insufficient topic-related text for row {card['source_row']}")

    def row(condition, text, target=None, midpoint=None, present=False):
        tokens = len(encode(text).ids)
        if target is not None and tokens != target:
            raise ValueError(f"Context length mismatch: {card['source_row']} {condition}")
        if has_alias(text, card["aliases"]) != present:
            raise ValueError(f"Context evidence mismatch: {card['source_row']} {condition}")
        return {
            "context_id": f"nq-val-{card['source_row']}-{condition}-{target or 'control'}",
            "question_id": card["question_id"], "source_row": card["source_row"], "question": card["question"],
            "condition": condition, "context_tokens": tokens, "target_tokens": target,
            "evidence_midpoint_fraction": midpoint, "evidence_present": present, "context": text,
        }

    block = "\n\n" + evidence + "\n\n"
    for length in LENGTHS:
        absent = fit(background, length)
        if hits := clues(absent, card):
            raise ValueError(f"Clue after assembly: row {card['source_row']}, {length}: {hits}")
        for position, fraction in POSITIONS.items():
            start_token = round(length * fraction - len(encode(block).ids) / 2)
            cursor = encoded.offsets[start_token][0]
            boundary = re.search(r"\s", background[cursor:])
            split = cursor + boundary.start()
            text = fit(background[:split] + block + background[split:], length)
            midpoint = (len(encode(text[:text.index(evidence)]).ids) + len(encode(evidence).ids) / 2) / length
            if abs(midpoint - fraction) >= 0.005:
                raise ValueError(f"Evidence position outside tolerance: {card['source_row']} {position}")
            yield row(position, text, length, midpoint, True)
        yield row("no_evidence", absent, length)
    yield row("evidence_only", evidence, present=True)
    yield row("empty_context", "")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    cards = json.loads((WORK / "pilot_cards.json").read_bytes())
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    contexts, audits = [], []
    for card in cards:
        path = WORK / f"pool_{card['source_row']}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        pool = json.loads(path.read_bytes())
        if pool["question_id"] != card["question_id"]:
            raise ValueError(f"Pool does not match card: {path}")
        contexts.extend(contexts_for(card, pool, tokenizer))
        audits.append({
            "source_row": card["source_row"], "question_id": card["question_id"],
            "pool_tokens": pool["tokens"], "paragraphs": len(pool["passages"]),
            "rejected_paragraphs": len(pool["rejected"]), "sources": pool["sources"],
            "failed_sources": pool["failed_sources"], "composed_no_evidence_checks": {
                str(length): "no rule hit" for length in LENGTHS
            },
        })
    if len(contexts) != 140 or len({row["context_id"] for row in contexts}) != 140:
        raise ValueError("Expected 140 unique contexts")
    write_jsonl(WORK / "contexts.jsonl", contexts)
    columns = [field for field in contexts[0] if field != "context"]
    with (WORK / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(contexts)
    write_json(WORK / "prompts.json", PROMPTS)
    write_jsonl(WORK / "prompt_requests.jsonl", (
        {"context_id": row["context_id"], "prompt_id": prompt_id, "instruction": instruction}
        for row in contexts for prompt_id, instruction in PROMPTS.items()
    ))
    write_json(WORK / "audit.json", {
        "scope": "Topic-curated dated English Wikipedia article pools, lexical and question-specific clue screening",
        "answer_blind_review": "Pending. Rule results do not establish absence of semantic leakage.",
        "pool_tokenizer": "Qwen2.5-7B-Instruct",
        "questions": audits,
    })
    print(f"{len(contexts)} contexts; {len(contexts) * len(PROMPTS)} prompt-context pairs.")
