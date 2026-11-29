import json
from html.parser import HTMLParser
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SMOKE_DATA = ROOT / "archive" / "data"

LENGTHS = (4096, 8192, 16384)
POSITIONS = {"beginning": 0.10, "middle": 0.50, "end": 0.90}

def normalized(text):
    return "".join(
        letter for letter in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(letter)
    )

def has_alias(text, aliases):
    return any(re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", normalized(text)) for a in aliases)


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.buffer = None

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.buffer = []

    def handle_data(self, data):
        if self.buffer is not None:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "p" and self.buffer is not None:
            value = " ".join(re.sub(r"\[\d+\]", "", "".join(self.buffer)).split())
            self.items.append(value)
            self.buffer = None


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
