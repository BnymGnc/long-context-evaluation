import html,json,re,sys
from pathlib import Path
from common import DATA, has_alias
from collect_pilot10_passages import WORK,write_json

folder=Path(sys.argv[1])
spec={
 4:(0,"May 18, 2018",["May 18, 2018","18 May 2018","May 18 2018"],"When was Deadpool 2 scheduled to be released in the United States?"),
 19:(1,"Rapid destruction of donor red blood cells by host antibodies",["rapid destruction of the donor red blood cells by host antibodies"],None),
 38:(0,"291",["291","291 episodes"],None),
 55:(0,"Beneath the liver",["beneath the liver"],None),
 59:(1,"Yaya Touré",["Yaya Touré","Touré"],None),
 63:(2,"Constitutional right",["constitutional right"],"What legal status does the right to property have under the Constitution of India?"),
 69:(1,"Tulsa, Oklahoma",["Tulsa, Oklahoma","Tulsa"],None),
}
cards=json.loads((DATA / "pilot_cards.json").read_bytes())
for name in ("nq_pilot_source.json","nq_pilot_source_more.json","nq_pilot_partial_complete.json"):
 for record in json.loads((folder/name).read_bytes())["rows"]:
    row=record["row_idx"]
    if row not in spec or any(c["source_row"]==row for c in cards): continue
    idx,gold,aliases,reworded=spec[row]
    item=record["row"]; doc=item["document"]; question=item["question"]["text"]
    annotation=item["annotations"]; short=annotation["short_answers"][idx]["text"]
    answer=annotation["long_answer"][idx]
    start,end=tuple(answer[k] for k in ("start_token","end_token"))
    tokens=doc["tokens"]
    text=re.sub(r"\s+([,.;:)])",r"\1"," ".join(t for t,h in zip(tokens["token"][start:end],tokens["is_html"][start:end]) if not h))
    if row==59:
        excerpt=re.search(r"\b2014\s+1st\s+Yaya Touré.{0,150}?(?=\s+2nd|\s+2015|$)",text)
        if not excerpt: raise ValueError("Could not locate the 2014 winning table row")
        text=excerpt.group()
    if not any(has_alias(a,aliases) for a in short) or not has_alias(text,aliases): raise ValueError(row)
    card={"source_dataset":"google-research-datasets/natural_questions","source_split":"validation",
          "source_row":row,"question_id":item["id"],"original_question":question,"question":reworded or question,
          "source_title":doc["title"],"source_url":html.unescape(doc["url"]).replace("wikipedia.org//","wikipedia.org/"),
          "annotation_index":idx,"annotated_answer":short,"gold":gold,"aliases":aliases,
          "evidence_token_span_in_source":[start,end],"evidence":text}
    if row==59: card["evidence_note"]="Excerpt selects the winning 2014 row within the annotated long answer."
    cards.append(card)
assert len(cards)==10 and len({card["question_id"] for card in cards})==10
WORK.mkdir(parents=True,exist_ok=True)
write_json(WORK/"pilot_cards.json",cards)
write_json(WORK/"main_exclusions.json",{"source_split":"validation","validation_rows":sorted(c["source_row"] for c in cards),
                                     "question_ids":[c["question_id"] for c in cards],"usage":"Exclude both row and question ID at main-set selection."})
for c in cards: print(c["source_row"],c["question"],c["gold"])
