import hashlib
import json
from pathlib import Path
import zipfile

from tokenizers import Tokenizer

from local_llama import PROMPT

from common import DATA, ROOT
INPUT = ROOT / "local/data_inputs"
OUT = ROOT / "local/transfer20"
REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"

# Character ranges were selected by inspecting the question-answer relation in the full original document.
REVIEWED = {
    2: [(2830, 3004)], 3: [(725, 1000)], 5: [(14490, 14735)],
    9: [(31035, 31270)], 12: [(17211, 17653)], 14: [(39100, 40100)],
    23: [(2705, 2790), (28245, 28555)], 42: [(6785, 7040)],
    60: [(16176, 16559), (19330, 19612)],
    61: [(34087, 34361), (41039, 41445)],
    70: [(31208, 31330), (39316, 39790), (43343, 43745)],
    76: [(7760, 7971)], 94: [(35569, 35929)], 145: [(41256, 41804), (42491, 42711)],
    148: [(30261, 30456)], 153: [(8475, 8700)], 156: [(31220, 31430)],
    166: [(669, 903), (3903, 4101)], 170: [(30762, 31001)], 171: [(33969, 34157)],
}


def build():
    qwen = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    mistral = Tokenizer.from_file(str(INPUT / "mistral_tokenizer.json"))
    with zipfile.ZipFile(INPUT / "longbench.zip") as archive:
        name, = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == "narrativeqa.jsonl"]
        source = list(map(json.loads, archive.read(name).splitlines()))
    if len(source) != 200:
        raise ValueError("Expected the 200-row LongBench NarrativeQA split")

    def count(tok, text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    rows = []
    for row_number, offsets in REVIEWED.items():
        row = source[row_number]
        doc = row["context"]
        query = row["input"]
        if row["language"] != "en" or row["dataset"] != "narrativeqa":
            raise ValueError("Unexpected source split")
        sizes = {"qwen": count(qwen, doc), "mistral": count(mistral, doc)}
        body = f"{PROMPT}\n\nContext:\n{doc}\n\nQuestion: {query}\nAnswer:"
        rendered = {
            "qwen": count(qwen, f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"),
            "mistral": count(mistral, f"<s>[INST] {body} [/INST]"),
        }
        if max(sizes.values()) > 16384 or max(rendered.values()) + 64 > 16384:
            raise ValueError(f"Input exceeds token window: {row_number}")
        spans = [{"start": start, "end": end, "text": doc[start:end]} for start, end in offsets]
        if not all(0 <= item["start"] < item["end"] <= len(doc) for item in spans):
            raise ValueError(f"Invalid evidence offsets: {row_number}")
        rows.append({
            "id": row["_id"], "source_row": row_number, "source": "zai-org/LongBench",
            "source_revision": REVISION, "subset": "narrativeqa", "split": "test", "language": "en",
            "question": query, "answers": row["answers"], "context": doc,
            "document_sha256": hashlib.sha256(doc.encode()).hexdigest(), "context_tokens": sizes,
            "estimated_formatted_p1_tokens": rendered, "evidence_spans": spans,
            "evidence_review": "Question, reference answer and original excerpts reviewed together.",
        })
    if len(rows) != 20 or len({row["id"] for row in rows}) != 20:
        raise ValueError("Expected 20 unique pairs")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "narrativeqa20.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "pairs": len(rows), "distinct_documents": len({row["document_sha256"] for row in rows}),
        "max_context_tokens": {model: max(row["context_tokens"][model] for row in rows)
                               for model in ("qwen", "mistral")},
        "max_estimated_formatted_p1_tokens": {model: max(row["estimated_formatted_p1_tokens"][model] for row in rows)
                                            for model in ("qwen", "mistral")},
        "output_headroom_tokens": 64,
        "limitation": "Pairs share documents. Use the document SHA-256 as the grouping key.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
