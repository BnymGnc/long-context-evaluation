import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urlencode, urlsplit, unquote

from common import ROOT
DIR = ROOT / "local/main80"
PILOT = ROOT / "local/wikipedia_pilot10"
REPO = "google-research-datasets/natural_questions"
VIEWER = "https://datasets-server.huggingface.co/rows"
STOP = re.compile(r"\b(?:next|current(?:ly)?|right now|this year|most recent|latest|today|upcoming|only fruit)\b",re.I)


def canonical_title(title):
    return " ".join(unicodedata.normalize("NFKC", unquote(title)).replace("_"," ").casefold().split())


def page_keys(title, url):
    path = unquote(urlsplit(url).path)
    url_title = path.split("/wiki/",1)[-1] if "/wiki/" in path else ""
    return {key for value in (title,url_title) if (key := canonical_title(value))}


def fetch(offset):
    dst=DIR/f"nq_{offset:04}.json"
    if dst.is_file():
        return json.loads(dst.read_bytes())["rows"]
    query=urlencode({"dataset":REPO,"config":"default","split":"validation","offset":offset,"length":10})
    stage=dst.with_suffix(".tmp")
    subprocess.run(["curl.exe","-fsSL","--retry","2","--max-time","120",VIEWER+"?"+query,"-o",str(stage)],check=True)
    body=json.loads(stage.read_bytes())
    stage.replace(dst)
    return body["rows"]


def clean_text(s):
    return re.sub(r"\s+([,.;:)])",r"\1"," ".join(s.split()))


def pick(record, min_votes=2):
    if record.get("truncated_cells"):
        return None
    row=record["row"]
    question=row["question"]["text"]
    if STOP.search(question) or len(question.split())<5:
        return None
    doc=row["document"]
    annotations=row["annotations"]
    short=annotations["short_answers"]
    eligible=[(ix,clean_text(values["text"][0])) for ix,values in enumerate(short)
              if len(values["text"])==1 and 1<=len(values["text"][0].split())<=10]
    if not eligible:
        return None
    counts=Counter(canonical_title(text) for _,text in eligible)
    gold,n=counts.most_common(1)[0]
    if n<min_votes or any(other==n for answer,other in counts.items() if answer!=gold):
        return None
    index,answer=next((i,text) for i,text in eligible if canonical_title(text)==gold)
    if len(answer)<2 or re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",question,re.I):
        return None
    if any(len(s["text"])>1 for s in short):
        return None
    span=annotations["long_answer"][index]
    start,end=(span["start_token"],span["end_token"])
    if not 0<=start<end or end-start>750:
        return None
    tokens=doc["tokens"]
    evidence=clean_text(" ".join(t for t,h in zip(tokens["token"][start:end],tokens["is_html"][start:end]) if not h))
    if not re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",evidence,re.I):
        return None
    url=html.unescape(doc["url"]).replace("wikipedia.org//","wikipedia.org/")
    return {"dataset":REPO,"split":"validation","source_row":record["row_idx"],"question_id":row["id"],
            "question":question,"source_title":doc["title"],"source_url":url,"gold":answer,"aliases":[answer],
            "support_voters":n,"evidence":evidence,"source_token_span":[start,end]}


def collect(target, max_offset):
    exclusions=json.loads((PILOT/"main_exclusions.json").read_bytes())
    pilot=json.loads((PILOT/"pilot_cards.json").read_bytes())
    denied={key for card in pilot for key in page_keys(card["source_title"],card["source_url"])}
    pilot_ids=set(exclusions["question_ids"])
    pilot_rows=set(exclusions["validation_rows"])
    cards=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0,max_offset,60):
            offsets=range(start,min(start+60,max_offset),10)
            for offset, task in zip(offsets,[pool.submit(fetch,offset) for offset in offsets]):
                try:
                    batch=task.result()
                except (subprocess.SubprocessError,ValueError,KeyError) as exc:
                    print(f"Offset {offset} unavailable: {exc}",flush=True)
                    continue
                for row in batch:
                    if row["row_idx"] in pilot_rows or row["row"]["id"] in pilot_ids:
                        continue
                    card=pick(row)
                    if card is None:
                        continue
                    keys=page_keys(card["source_title"],card["source_url"])
                    if not keys or denied.intersection(keys):
                        continue
                    denied.update(keys)
                    cards.append(card)
                    dst=DIR/"cards.jsonl"
                    stage=dst.with_suffix(".tmp")
                    stage.write_text("".join(json.dumps(card,ensure_ascii=False)+"\n" for card in cards),encoding="utf-8")
                    stage.replace(dst)
                    print(f"{len(cards)}/{target} row={card['source_row']} page={card['source_title']}",flush=True)
                    if len(cards)==target:
                        return
    raise RuntimeError(f"Selected {len(cards)} of {target} by row {max_offset}")


def write_final_sample(cards, available, origin):
    path = DIR/"main_cards80.jsonl"
    staged = path.with_suffix(".tmp")
    staged.write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cards),encoding="utf-8")
    staged.replace(path)
    summary={"questions":len(cards),"validation_rows_considered":available,"source_access":origin,
             "single_annotation_manual_review":sum(c["support_voters"]==1 for c in cards),
             "pilot_excluded_by":["validation row","question ID","normalized Wikipedia title"],
             "status":"candidate sample; evidence and distractor audits pending"}
    (DIR/"sample_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


def from_cache(target):
    exclusions=json.loads((PILOT/"main_exclusions.json").read_bytes())
    pilot=json.loads((PILOT/"pilot_cards.json").read_bytes())
    denied={key for card in pilot for key in page_keys(card["source_title"],card["source_url"])}
    rows={record["row_idx"]:record for path in sorted(DIR.glob("nq_*.json"))
          for record in json.loads(path.read_bytes())["rows"]}
    rows={idx:record for idx,record in rows.items() if idx not in exclusions["validation_rows"]
          and record["row"]["id"] not in exclusions["question_ids"]}
    pool=[card for idx in sorted(rows) if (card:=pick(rows[idx],min_votes=1))]
    pool.sort(key=lambda card:(-min(card["support_voters"],2),card["source_row"]))
    cards=[]
    for card in pool:
        keys=page_keys(card["source_title"],card["source_url"])
        if not keys or denied.intersection(keys):
            continue
        denied.update(keys)
        card["review_status"]="single_annotation_manual_review" if card["support_voters"]==1 else "multiple_agreeing_annotations"
        cards.append(card)
        if len(cards)==target:
            break
    if len(cards)!=target:
        raise ValueError(f"Cache provided only {len(cards)} unique candidates")
    write_final_sample(cards,len(rows),"Natural Questions Dataset Viewer cached validation rows")


def parquet_rows(path):
    fields=["id","question","document","annotations"]
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        import duckdb
        with duckdb.connect(config={"threads":1}) as db:
            cursor=db.execute("SELECT id, question, document, annotations FROM read_parquet(?)",[str(path)])
            while batch:=cursor.fetchmany(32):
                yield from (dict(zip(fields,row)) for row in batch)
    else:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=32,columns=fields,use_threads=False):
            yield from batch.to_pylist()


def from_parquet(target, path):
    exclusions=json.loads((PILOT/"main_exclusions.json").read_bytes())
    pilot=json.loads((PILOT/"pilot_cards.json").read_bytes())
    denied={key for card in pilot for key in page_keys(card["source_title"],card["source_url"])}
    cards=[]
    for idx,row in enumerate(parquet_rows(path)):
        if idx in exclusions["validation_rows"] or row["id"] in exclusions["question_ids"]:
            continue
        card=pick({"row_idx":idx,"row":row})
        if not card:
            continue
        keys=page_keys(card["source_title"],card["source_url"])
        if not keys or denied.intersection(keys):
            continue
        denied.update(keys)
        card["review_status"]="multiple_agreeing_annotations"
        cards.append(card)
        if len(cards)==target:
            write_final_sample(cards,idx+1,"Pinned Natural Questions validation shard 0")
            return
    raise ValueError(f"Parquet shard supplied {len(cards)} eligible questions")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--max-offset",type=int,default=1800)
    parser.add_argument("--cached-only",action="store_true")
    parser.add_argument("--first-validation-shard",type=Path)
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.first_validation_shard:
        from_parquet(80,args.first_validation_shard)
    elif args.cached_only:
        from_cache(80)
    else:
        collect(80,args.max_offset)
