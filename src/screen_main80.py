import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlencode

from tokenizers import Tokenizer

from common import DATA, ROOT, normalized
from select_main80 import DIR, PILOT, page_keys

SNAPSHOT="20231101.en"
SEARCH="https://datasets-server.huggingface.co/search"
TARGET=17000
STOP=set("what which where when whom who whose how much many did does do is was were be have in on at from by that this there they he she the a an has had to for after before because and of his her their why list first last year season number people known movie film name".split())
MONTHS="january february march april may june july august september october november december".split()


def terms(text):
    return set(re.findall(r"[a-z0-9]+",normalized(text)))-STOP


def plain(text):
    return " ".join(re.findall(r"\w+", normalized(text)))


def shingle(text):
    words=plain(text).split()
    return set(zip(words,words[1:],words[2:],words[3:],words[4:]))


def aliases(answer, question=""):
    variants={plain(answer)}
    short=re.sub(r"\s*\([^)]*\)\s*$","",answer)
    variants.add(plain(short))
    m=re.fullmatch(r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})",normalized(answer))
    if m and m[1] in MONTHS:
        variants.update({f"{m[2]} {m[1]} {m[3]}",f"{m[1][:3]} {m[2]} {m[3]}",
                         f"{m[3]} {MONTHS.index(m[1])+1:02} {int(m[2]):02}"})
    if re.fullmatch(r"[\d,.\s]+",answer):
        variants.add(re.sub(r"[^\d]","",answer))
    name_parts=re.findall(r"[^\W\d_]+",answer)
    if question.casefold().startswith(("who ", "whose ")) and len(name_parts) in (2,3) and all(
        part[0].isupper() for part in name_parts
    ) and len(name_parts[-1])>=4:
        variants.add(plain(name_parts[-1]))
    return {alias for alias in variants if alias}


def rule_snapshot(card, text):
    normalized_text=plain(text)
    answer=card["gold"]
    if any(f" {alias} " in f" {normalized_text} " for alias in aliases(answer,card["question"])):
        return "answer_variant"
    if answer.replace(",","").isdecimal() and re.search(r"(?<![0-9])"+r"[,.\s]*".join(re.escape(c) for c in answer if c.isdecimal())+r"(?![0-9])",text):
        return "numeric_variant"
    if card["evidence"] and plain(card["evidence"]) in normalized_text:
        return "exact_evidence"
    return None


def perform_search(query, offset, scratch):
    key=sha256(f"{query}/{offset}".encode()).hexdigest()[:20]
    path=scratch/f"{key}.json"
    if not path.exists():
        url=SEARCH+"?"+urlencode({"dataset":"wikimedia/wikipedia","config":SNAPSHOT,"split":"train",
                                 "query":query,"offset":offset,"length":12})
        process=subprocess.run(["curl.exe","-fsSL","--retry","1","--max-time","40",url],
                               capture_output=True,check=True)
        body=json.loads(process.stdout)
        path.write_bytes(process.stdout)
    else:
        body=json.loads(path.read_bytes())
    return body


def process(card, pilot_keys):
    row=card["source_row"]
    out=DIR/"pools"/f"{row}.json"
    if out.is_file() and json.loads(out.read_bytes())["pool_tokens"]>=TARGET:
        return
    cache=DIR/"search"
    tokenizer=Tokenizer.from_file(str(DATA / "tokenizer.json"))
    answer_set=terms(card["gold"])
    title_words=terms(card["source_title"])-answer_set
    question_words=terms(card["question"])-answer_set
    query_title=" ".join(w for w in re.findall(r"\w+",card["source_title"]) if normalized(w) in title_words)
    query_question=" ".join(w for w in re.findall(r"\w+",card["question"]) if normalized(w) in question_words)
    queries=list(dict.fromkeys(q for q in (query_title,query_question,query_title+" "+query_question) if q.strip()))
    denied=pilot_keys|page_keys(card["source_title"],card["source_url"])
    excluded_ids=set()
    sources,passages,errors=[],[],[]
    stats=Counter()
    seen=set()
    evidence_ngrams=shingle(card["evidence"])
    total=0
    for query in queries:
        if total>=TARGET:
            break
        for offset in (0,12,24):
            if total>=TARGET:
                break
            try:
                result=perform_search(query,offset,cache)
            except (subprocess.SubprocessError, ValueError, KeyError) as exc:
                errors.append(str(exc))
                continue
            for item in result["rows"]:
                article=item["row"]
                if article["id"] in excluded_ids or page_keys(article["title"],article["url"]) & denied:
                    continue
                excluded_ids.add(article["id"])
                if item.get("truncated_cells"):
                    stats["truncated_snapshot_row"]+=1
                    continue
                text=article["text"]
                headline=terms(article["title"])
                lead=terms(text[:3500])
                anchors=title_words|question_words
                related=(headline & title_words) or len((headline|lead) & anchors)>=min(2,len(anchors))
                if not anchors or not related:
                    stats["low_topic_overlap_articles"]+=1
                    continue
                if rule_snapshot(card,article["title"]):
                    stats["answer_in_title"]+=1
                    continue
                found=0
                for idx,paragraph in enumerate(re.split(r"\n+",text),1):
                    if len(paragraph.split())<25:
                        continue
                    stats["paragraphs_screened"]+=1
                    canonical=plain(paragraph)
                    rejection=rule_snapshot(card,paragraph)
                    if not rejection and canonical in seen:
                        rejection="duplicate"
                    grams=shingle(paragraph) if not rejection else set()
                    if not rejection and len(grams & evidence_ngrams)>=min(len(grams),len(evidence_ngrams))*0.65 and len(grams & evidence_ngrams)>=4:
                        rejection="near_duplicate_evidence"
                    if rejection:
                        stats[rejection]+=1
                        continue
                    seen.add(canonical)
                    passages.append({"page_id":article["id"],"paragraph":idx,"text":paragraph})
                    found+=1
                if found:
                    sources.append({key:article[key] for key in ("id","title","url")})
            combined="\n\n".join(item["text"] for item in passages)
            total=len(tokenizer.encode(combined,add_special_tokens=False).ids)
    combined="\n\n".join(item["text"] for item in passages)
    status="ready_for_semantic_review" if total>=TARGET and not rule_snapshot(card,combined) else "needs_more_sources_or_review"
    payload={"question_id":card["question_id"],"source_row":row,"snapshot":SNAPSHOT,
             "search_scope":"Hugging Face Dataset Viewer partial full-text index",
             "pool_tokens":total,"status":status,"sources":sources,"rules":dict(stats),
             "assembled_rule_hit":rule_snapshot(card,combined),"errors":errors,"passages":passages}
    stage=out.with_suffix(".tmp")
    stage.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
    stage.replace(out)
    print(f"row={row} tokens={total} {status}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch-minutes",type=int,default=0)
    args=parser.parse_args()
    for path in (DIR/"pools",DIR/"search"):
        path.mkdir(parents=True,exist_ok=True)
    cards=DIR/"cards.jsonl"
    denied={key for card in json.loads((PILOT/"pilot_cards.json").read_bytes())
            for key in page_keys(card["source_title"],card["source_url"])}
    deadline=time.monotonic()+args.watch_minutes*60
    visited=set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            rows=list(map(json.loads,cards.read_bytes().splitlines())) if cards.is_file() else []
            selected=[row for row in rows if row["source_row"] not in visited]
            list(pool.map(lambda row:process(row,denied),selected))
            visited.update(row["source_row"] for row in selected)
            if len(visited)>=80 or time.monotonic()>=deadline:
                break
            time.sleep(20)
