import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from _paths import ROOT
from common import DATA, LENGTHS, POSITIONS, has_alias, normalized, read_jsonl
from nobel_clues import ANSWER_VARIANTS, CLUES, NAME_CLUES

ABSTENTION = re.compile(
    r"\b(?:insufficient[\s_-]*(?:context|information|evidence)|"
    r"(?:cannot|can['’]t|could not|couldn['’]t|unable to)\s+(?:find|determine|identify|tell|answer|infer)|"
    r"(?:not|never)\s+(?:explicitly\s+)?(?:mentioned|stated|provided|specified|given|included|available|found)|"
    r"(?:not enough|no relevant)\s+(?:context|information|evidence)|"
    r"(?:does not|doesn['’]t)\s+(?:mention|state|say|specify|provide|identify|contain)|"
    r"(?:i\s+)?(?:do not|don['’]t)\s+know|unknown\s+from\s+(?:the\s+)?(?:provided\s+)?context)\b",
    re.IGNORECASE,
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scan(text, aliases, evidence):
    plain = normalized(text)
    hits = {name: sorted({m.group() for m in re.finditer(pattern, plain)})
            for name, pattern in CLUES.items()}
    alias_hits = [alias for alias in aliases if has_alias(text, [alias])]
    if alias_hits:
        hits["answer_alias"] = alias_hits
    if normalized(evidence) in plain:
        hits["source_evidence_overlap"] = ["full annotated evidence"]
    return {name: matches for name, matches in hits.items() if matches}


def build(out, card):
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    sources = json.loads((ROOT / "local/wikipedia_pilot_candidates.json").read_bytes())
    evidence = card["evidence"]
    aliases = (*card["aliases"], *ANSWER_VARIANTS, *NAME_CLUES)
    kept, filtered, seen = [], [], set()
    offset = 0

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    for source in sources:
        for number, paragraph in enumerate(source["candidates_pending_semantic_review"], 1):
            text = re.sub(r"\(\s*Template:Lang-[\w-]+\s*\)", "", paragraph)
            text = " ".join(text.split())
            provenance = {
                "title": source["title"], "url": source["url"],
                "candidate_index": number, "topical": source["question_id"] == card["question_id"],
            }
            hits = scan(text, aliases, evidence)
            if hits or normalized(text) in seen:
                filtered.append({**provenance, "hits": hits or {"duplicate": [True]}})
                continue
            seen.add(normalized(text))
            kept.append({**provenance, "text": text, "start": offset, "end": offset + len(text)})
            offset += len(text) + 2
    if kept != sorted(kept, key=lambda item: not item["topical"]):
        raise ValueError("Source file must list the target card's topics first")
    background = "\n\n".join(item["text"] for item in kept)
    draft = tokenizer.encode(background, add_special_tokens=False)
    if len(draft.ids) < max(LENGTHS):
        raise ValueError("Too little unique Wikipedia text after screening")

    def fit(text, target):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        # Use a prefix and a character offset so UTF-8 and source text stay intact.
        stop = encoded.offsets[target - 1][1]
        for _ in range(60):
            prefix = text[:stop]
            difference = target - len(encode(prefix))
            if difference == 0:
                return prefix
            stop += 1 if difference > 0 else -1
        raise ValueError(f"Could not fit {target} tokens at the last passage boundary")

    rows, audits = [], []

    def row(condition, context, length=None, midpoint=None, evidence_present=False):
        count = len(encode(context))
        if length is not None and count != length:
            raise ValueError(f"Incorrect token count for {condition}: {count}")
        if has_alias(context, aliases) != evidence_present or (evidence in context) != evidence_present:
            raise ValueError(f"Unexpected evidence for {condition}/{length}")
        rows.append({
            "question_id": card["question_id"], "question": card["question"],
            "condition": condition, "context_tokens": count, "target_tokens": length,
            "evidence_midpoint_fraction": midpoint, "evidence_present": evidence_present,
            "context": context, "pilot_status": "dated Wikipedia passages with lexical clue screening",
        })

    for length in LENGTHS:
        absent = fit(background, length)
        hits = scan(absent, aliases, evidence)
        if hits:
            raise ValueError(f"Residual clues in {length}: {hits}")
        used = []
        for item in kept:
            if item["start"] >= len(absent):
                break
            end = min(len(absent), item["end"])
            used.append({k: v for k, v in item.items() if k not in ("start", "end", "text")} |
                        {"passage_tokens": len(encode(absent[item["start"]:end])),
                         "partial": end < item["end"]})
        audits.append({"context_tokens": length, "sources": used, "hits": hits})
        block = "\n\n" + evidence + "\n\n"
        for condition, fraction in POSITIONS.items():
            target_start = round(length * fraction - len(encode(block)) / 2)
            cursor = draft.offsets[target_start][0]
            # Insert between words without disturbing the shared distractor order.
            split = next(match.start() for match in re.finditer(r"\s", background) if match.start() >= cursor)
            text = fit(background[:split] + block + background[split:], length)
            midpoint = (len(encode(text[:text.index(evidence)])) + len(encode(evidence)) / 2) / length
            if abs(midpoint - fraction) >= 0.005:
                raise ValueError(f"Evidence placement outside tolerance: {condition}/{length}")
            row(condition, text, length, midpoint, True)
        row("no_evidence", absent, length)
    row("evidence_only", evidence, evidence_present=True)
    row("empty_context", "")

    contexts = out / "contexts.jsonl"
    with contexts.open("w", encoding="utf-8", newline="\n") as stream:
        for item in rows:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    columns = [key for key in rows[0] if key not in ("question", "context", "pilot_status")]
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "leakage_audit.json", {
        "aliases": aliases, "clue_patterns": CLUES, "removed_passages": filtered,
        "no_evidence_contexts": audits, "evidence_source": card["source_url"],
    })
    report = [
        "# Röntgen Wikipedia context audit", "", f"Question: {card['question']}", "",
        "Passages are taken in local candidate-file order. Nobel and Swedish Academy passages come first.",
        "The larger inputs are extended with distinct passages from the other pilot topics.",
        "Contexts share a distractor prefix. Gold evidence displaces the tail within the fixed token budget.",
        "", "| No-evidence context | Sources and passage counts | Topical passage tokens | Rule hits |",
        "| --- | --- | ---: | ---: |",
    ]
    for audit in audits:
        counts = Counter(item["title"] for item in audit["sources"])
        breakdown = "; ".join(f"{title} ({n})" for title, n in counts.items())
        topical = sum(item["passage_tokens"] for item in audit["sources"] if item["topical"])
        report.append(f"| {audit['context_tokens']} | {breakdown} | {topical} | {len(audit['hits'])} |")
    report += [
        "", "Passage token subtotals exclude separators. The final passage may be partial.",
        f"The target-question screen removed {len(filtered)} passages before assembly.",
        "Rules cover name variants, the award year, inaugural-physics-award formulations, discovery and biographical clues.",
        "A clean rule scan does not guarantee absence of implicit clues. The JSON audit lists the exact revisions and candidate indices.",
        "",
    ]
    (out / "leakage_audit.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def label(out, card):
    contexts = read_jsonl(out / "contexts.jsonl")
    responses = read_jsonl(out / "responses.jsonl")
    metadata = json.loads((out / "run_metadata.json").read_bytes())
    if len(contexts) != 14 or len(responses) != 14 or metadata["completed_rows"] != 14:
        raise ValueError("Expected exactly 14 completed responses")
    if hashlib.sha256((out / "contexts.jsonl").read_bytes()).hexdigest() != metadata["contexts_sha256"]:
        raise ValueError("Response run used a different context file")
    log = (out / "server.log").read_text(encoding="utf-8")
    truncations = re.findall(r"\btruncated = ([01])\b", log)
    if truncations != ["0"] * 14:
        raise ValueError(f"Could not verify all inputs were untruncated: {truncations}")
    keys = ("question_id", "condition", "target_tokens", "context_tokens", "evidence_present")
    labels = []
    for context, response in zip(contexts, responses):
        if any(context[key] != response[key] for key in keys):
            raise ValueError("Response does not align with generated context")
        answer = response["response"].strip()
        # An actual answer with a hedging clause is still an answer.
        explicit_alias = has_alias(answer, (*card["aliases"], *ANSWER_VARIANTS))
        denies_alias = explicit_alias and bool(re.search(
            r"(?i)\b(?:not|wasn't|isn't)\s+(?:wilhelm(?:\s+conrad)?\s+)?r[öo](?:e)?ntgen\b", answer))
        abstention = not explicit_alias and bool(ABSTENTION.search(answer))
        correct = explicit_alias and not denies_alias
        labels.append({
            **{key: context[key] for key in keys}, "factual_correctness": correct,
            "textual_support": correct and context["evidence_present"], "abstention": abstention,
            "finish_reason": response["finish_reason"], "response": answer,
        })
    with (out / "labels.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    print(f"Labelled {len(labels)} aligned responses; confirmed no input truncation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and score the single-question Röntgen Wikipedia pilot")
    parser.add_argument("operation", choices=["build", "label"])
    parser.add_argument("--output", type=Path, default=ROOT / "local/qwen7b_wikipedia_rontgen")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    card = json.loads((DATA / "pilot_cards.json").read_bytes())[0]
    {"build": build, "label": label}[args.operation](args.output, card)
