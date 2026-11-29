import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import sqlite3
from urllib.parse import parse_qs, urlencode, urlsplit
import webbrowser

from common import ROOT
DATA = ROOT / "local/wikipedia_pilot10"
DB = ROOT / "local/review/labels.sqlite"
TOKEN = secrets.token_urlsafe(32)
CHOICES = {
    "leakage": {"leakage": ("var", "yok", "belirsiz")},
    "response": {
        "factual_correctness": ("doğru", "yanlış", "uygulanmaz", "belirsiz"),
        "textual_support": ("destekli", "desteksiz", "uygulanmaz", "belirsiz"),
        "abstention": ("evet", "hayır", "belirsiz"),
    },
}
TITLES = {"leakage": "Cevap sızıntısı", "factual_correctness": "Olgusal doğruluk",
          "textual_support": "Metin desteği", "abstention": "Yanıttan kaçınma"}

CSS = """
:root{font-family:system-ui,sans-serif;color:#172635;background:#f3f6f8}
body{max-width:960px;margin:auto;padding:24px} main,form.card{background:#fff;border:1px solid #d6dfe7;border-radius:12px;padding:20px;margin:16px 0}
nav{display:flex;flex-wrap:wrap;gap:18px} a{color:#075f79} h1{font-size:1.75rem} h2{font-size:1.22rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;line-height:1.65;max-height:55vh;overflow:auto;background:#f7f9fa;padding:16px;border-radius:8px}
label{display:block;margin:10px 0} select,input,textarea,button{font:inherit;padding:8px;max-width:100%}
textarea{width:96%} button{background:#075f79;color:white;border:0;border-radius:6px;cursor:pointer}
summary{cursor:pointer;color:#075f79} fieldset{margin:12px 0;border:1px solid #d6dfe7} .pager{display:flex;gap:16px;align-items:center} small{color:#47596a}
"""


def jsonl(path):
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # A generator can still be writing its final line.


def catalog(kind):
    contexts = {row["context_id"]: row for row in jsonl(DATA / "contexts.jsonl")}
    if kind == "leakage":
        with (DATA / "leakage_review_queue.csv").open(encoding="utf-8-sig", newline="") as source:
            queue = sorted(csv.DictReader(source), key=lambda item: item["priority"] != "first")
        return {row["context_id"]: contexts[row["context_id"]] for row in queue}
    gold = {row["question_id"]: row["gold"]
            for row in json.loads((DATA / "pilot_cards.json").read_bytes())}
    entries = {}
    for path in sorted(DATA.glob("*/responses.jsonl")):
        for row in jsonl(path):
            cid = row.get("context_id")
            if cid not in contexts or not isinstance(row.get("response"), str):
                continue
            raw_key = f"{path.parent.name}/{cid}/{row.get('prompt_id', '')}"
            key = hashlib.sha256(raw_key.encode()).hexdigest()[:24]
            context = contexts[cid]
            entries[key] = {**context, "response": row["response"], "source_key": raw_key,
                            "reference": gold.get(context["question_id"], "")}
    return dict(sorted(entries.items()))


@contextmanager
def connect():
    db = sqlite3.connect(DB)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS annotation (
                reviewer TEXT, kind TEXT, item TEXT, source_key TEXT, values_json TEXT, note TEXT, updated_utc TEXT,
                PRIMARY KEY (reviewer, kind, item)
            )""")
            yield db
    finally:
        db.close()


def evaluate_form(kind, fields):
    return {key: fields.get(key, [""])[0] for key in CHOICES[kind]}


def link(kind, user, item=""):
    return "/?" + urlencode({"kind": kind, "reviewer": user, "item": item})


def render(kind, reviewer, item_id):
    items = catalog(kind)
    with connect() as db:
        saved = {key: (json.loads(values), note) for key, values, note in db.execute(
            "SELECT item,values_json,note FROM annotation WHERE reviewer=? AND kind=?", (reviewer, kind))}
    keys = list(items)
    if item_id not in items:
        item_id = next((key for key in keys if key not in saved), keys[0] if keys else "")
    menu = (f'<nav><a href="{escape(link("leakage",reviewer))}">Sızıntı incelemesi</a>'
            f'<a href="{escape(link("response",reviewer))}">Kör yanıt etiketleme</a></nav>')
    picker = (f'<form method="get"><input type="hidden" name="kind" value="{kind}">'
              f'<label>Değerlendirici kodu <input name="reviewer" required maxlength="32" value="{escape(reviewer)}"></label>'
              '<button>Oturumu aç</button></form>')
    body = ""
    if item_id:
        row = items[item_id]
        index = keys.index(item_id)
        prev = f'<a href="{escape(link(kind,reviewer,keys[index-1]))}">Önceki</a>' if index else ""
        following = f'<a href="{escape(link(kind,reviewer,keys[index+1]))}">Sonraki</a>' if index+1 < len(keys) else ""
        values, note = saved.get(item_id, ({}, ""))
        controls = []
        for key, choices in CHOICES[kind].items():
            options = '<option value="">Seçin</option>' + "".join(
                f'<option{" selected" if values.get(key)==choice else ""}>{escape(choice)}</option>' for choice in choices)
            controls.append(f'<label>{TITLES[key]} <select name="{key}" required>{options}</select></label>')
        response = f'<h2>Yanıt</h2><pre>{escape(row["response"])}</pre>' if kind == "response" else ""
        if kind == "response" and row["reference"]:
            response += f'<details><summary>Olgusal doğruluk için referans cevap</summary><p>{escape(row["reference"])}</p></details>'
        guide = ("Soruya verilen bir cevap yoksa doğruluk ve metin desteği için “uygulanmaz” seç. Bir iddia içeren yanıtı olgusal doğruluk ve kanıt desteği açısından ayrı değerlendir."
                 if kind == "response" else "Metin soruya cevap veriyor veya cevabı dolaylı olarak çıkarılabilir kılıyorsa “var” seç. İlgili alıntıyı nota ekle.")
        body = (f'<main><div class="pager">{prev}<span>{index+1}/{len(keys)} · {len(saved.keys() & items.keys())} kayıtlı</span>{following}</div>'
                f'<h2>Soru</h2><p>{escape(row["question"])}</p>{response}'
                f'<details{" open" if kind=="leakage" else ""}><summary>Bağlamı göster</summary><pre>{escape(row["context"])}</pre></details>'
                f'<p><small>{guide}</small></p><form method="post" action="/save">'
                f'<input type="hidden" name="csrf" value="{TOKEN}"><input type="hidden" name="kind" value="{kind}">'
                f'<input type="hidden" name="reviewer" value="{escape(reviewer)}"><input type="hidden" name="item" value="{escape(item_id)}">'
                f'{"".join(controls)}<label>Not veya kanıt alıntısı <textarea name="note" rows="4" maxlength="4000">{escape(note)}</textarea></label>'
                '<button>Kaydet ve ilerle</button></form></main>')
    else:
        body = '<main><p>Bu bölüm için henüz okunabilir kayıt yok.</p></main>'
    return (f'<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Capstone inceleme</title><style>{CSS}</style><body><h1>Capstone inceleme</h1>{menu}{picker}{body}</body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path != "/":
            return self.send_error(HTTPStatus.NOT_FOUND)
        query = parse_qs(parsed.query)
        kind = query.get("kind", ["leakage"])[0]
        reviewer = query.get("reviewer", ["reviewer-1"])[0]
        if kind not in CHOICES or not re.fullmatch(r"[\w.-]{1,32}", reviewer):
            return self.send_error(HTTPStatus.BAD_REQUEST)
        html = render(kind, reviewer, query.get("item", [""])[0]).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self):
        if self.path != "/save" or self.headers.get_content_type() != "application/x-www-form-urlencoded":
            return self.send_error(HTTPStatus.BAD_REQUEST)
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 64000:
            return self.send_error(HTTPStatus.BAD_REQUEST)
        fields = parse_qs(self.rfile.read(length).decode())
        read = lambda key: fields.get(key, [""])[0]
        kind, reviewer, item = (read(key) for key in ("kind", "reviewer", "item"))
        if not secrets.compare_digest(read("csrf"), TOKEN) or kind not in CHOICES or not re.fullmatch(r"[\w.-]{1,32}", reviewer):
            return self.send_error(HTTPStatus.BAD_REQUEST)
        items = catalog(kind)
        values = evaluate_form(kind, fields)
        if item not in items or any(value not in CHOICES[kind][key] for key, value in values.items()):
            return self.send_error(HTTPStatus.BAD_REQUEST)
        with connect() as db:
            db.execute("INSERT OR REPLACE INTO annotation VALUES(?,?,?,?,?,?,?)",
                       (reviewer,kind,item,items[item].get("source_key",item),json.dumps(values,ensure_ascii=False),
                        read("note")[:4000],datetime.now(timezone.utc).isoformat()))
            done = {row[0] for row in db.execute("SELECT item FROM annotation WHERE reviewer=? AND kind=?", (reviewer,kind))}
        next_id = next((key for key in items if key not in done), item)
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", link(kind, reviewer, next_id))
        self.end_headers()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--export",type=Path)
    args=parser.parse_args()
    DB.parent.mkdir(parents=True,exist_ok=True)
    if args.export:
        with connect() as db, args.export.open("w",encoding="utf-8-sig",newline="") as output:
            cursor=db.execute("SELECT * FROM annotation ORDER BY reviewer,kind,item")
            writer=csv.writer(output)
            writer.writerow([col[0] for col in cursor.description])
            writer.writerows(cursor)
    else:
        url=f"http://127.0.0.1:{args.port}/"
        server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
        print(url,flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()
