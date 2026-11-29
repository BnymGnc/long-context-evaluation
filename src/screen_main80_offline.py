import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import heapq
import json
import re
from pathlib import Path

from tokenizers import Tokenizer
from common import DATA
from screen_main80 import DIR, PILOT, TARGET, SNAPSHOT, terms, page_keys, rule_snapshot, plain, shingle


def wikipedia_rows(file):
    fields=["id","title","url","text"]
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        import duckdb
        with duckdb.connect(config={"threads":1}) as db:
            cursor=db.execute("SELECT id, title, url, text FROM read_parquet(?)",[str(file)])
            while batch:=cursor.fetchmany(64):
                yield from (dict(zip(fields,row)) for row in batch)
    else:
        for batch in parquet.ParquetFile(file).iter_batches(batch_size=64,columns=fields,use_threads=False):
            yield from batch.to_pylist()


def candidates(cards, files):
    inverted=defaultdict(set)
    signatures={}
    for card in cards:
        row=card["source_row"]
        title=terms(card["source_title"])-terms(card["gold"])
        question=terms(card["question"])-terms(card["gold"])
        signatures[row]=title,question
        for term in title|question:
            inverted[term].add(row)
    heaps=defaultdict(list)
    pilot_keys={key for card in json.loads((PILOT/"pilot_cards.json").read_bytes())
                for key in page_keys(card["source_title"],card["source_url"])}
    lookup={card["source_row"]:card for card in cards}
    unique_id=0
    for file in files:
        for item in wikipedia_rows(file):
            title=terms(item["title"])
            lead=terms(item["text"][:3500])
            matched=set().union(*(inverted[word] for word in (title|lead) & inverted.keys()))
            if not matched:
                continue
            page=page_keys(item["title"],item["url"])
            if page & pilot_keys or len(item["text"])<420:
                continue
            for row in matched:
                card=lookup[row]
                if page & page_keys(card["source_title"],card["source_url"]) or rule_snapshot(card,item["title"]):
                    continue
                title_terms, question_terms=signatures[row]
                anchors=title_terms|question_terms
                direct=title & title_terms
                common=(title|lead)&anchors
                if not direct and len(common)<max(2,min(len(anchors),3)):
                    continue
                score=5*len(direct)+3*len(title & question_terms)+len(common)
                unique_id+=1
                candidate=(score,len(item["text"]),unique_id,item)
                bucket=heaps[row]
                if len(bucket)<140:
                    heapq.heappush(bucket,candidate)
                elif candidate>bucket[0]:
                    heapq.heapreplace(bucket,candidate)
        print(f"Indexed {file.name}; {len(heaps)} questions have topic matches",flush=True)
    return heaps


def make_pool(card, ranked):
    tokenizer=Tokenizer.from_file(str(DATA / "tokenizer.json"))
    sources,passages,seen=[],[],set()
    removed=Counter()
    total=0
    evidence=shingle(card["evidence"])
    if not ranked:
        print(f"row={card['source_row']} no matched snapshot articles",flush=True)
    for *_, article in sorted(ranked,reverse=True):
        if total>=TARGET:
            break
        count=0
        for index,text in enumerate(re.split(r"\n+",article["text"]),1):
            if len(text.split())<25:
                continue
            removed["paragraphs_screened"]+=1
            canonical=plain(text)
            hit=rule_snapshot(card,text)
            if not hit and canonical in seen:
                hit="duplicate"
            grams=shingle(text) if not hit else set()
            common=len(grams & evidence)
            if not hit and common>=4 and common >= min(len(grams),len(evidence))*0.65:
                hit="near_duplicate_evidence"
            if hit:
                removed[hit]+=1
                continue
            seen.add(canonical)
            count+=1
            passages.append({"page_id":article["id"],"paragraph":index,"text":text})
        if count:
            sources.append({key:article[key] for key in ("id","title","url")})
        total=len(tokenizer.encode("\n\n".join(p["text"] for p in passages),add_special_tokens=False).ids)
    hit=rule_snapshot(card,"\n\n".join(p["text"] for p in passages))
    row=card["source_row"]
    out=DIR/"offline_pools"/f"{row}.json"
    stage=out.with_suffix(".tmp")
    stage.write_text(json.dumps({
        "question_id":card["question_id"],"source_row":row,"snapshot":SNAPSHOT,
        "pool_tokens":total,"status":"ready_for_semantic_review" if total>=TARGET and not hit else "underfilled_or_flagged",
        "sources":sources,"passages":passages,"rules":dict(removed),"assembled_rule_hit":hit
    },ensure_ascii=False),encoding="utf-8")
    stage.replace(out)
    print(f"row={row} tokens={total} residual={hit}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("wiki_parquet",nargs="+",type=Path)
    parser.add_argument("--cards",type=Path,default=DIR/"cards.jsonl")
    args=parser.parse_args()
    cards=list(map(json.loads,args.cards.read_bytes().splitlines()))
    if not cards:
        raise ValueError("No Natural Questions cards")
    (DIR/"offline_pools").mkdir(parents=True,exist_ok=True)
    ranking=candidates(cards,args.wiki_parquet)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda card:make_pool(card,ranking[card["source_row"]]),cards))
    results=[json.loads((DIR/"offline_pools"/f"{card['source_row']}.json").read_bytes()) for card in cards]
    summary={
        "snapshot":SNAPSHOT,
        "shards":[path.name for path in args.wiki_parquet],
        "questions_screened":len(results),
        "at_least_17000_tokens_without_rule_hits":sum(r["status"]=="ready_for_semantic_review" for r in results),
        "questions":[{key:r[key] for key in ("source_row","pool_tokens","status","assembled_rule_hit")}
                     for r in results],
    }
    (DIR/"pool_status.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
