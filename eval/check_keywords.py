import json
import re
from pathlib import Path

import fitz  # PyMuPDF

questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))


def pdf_text(name):
    doc = fitz.open(Path("data") / name)
    text = " ".join(page.get_text() for page in doc)
    text = text.replace("-\n", "-").replace("\n", " ")
    return re.sub(r"\s+", " ", text).lower()


cache = {}
problems = 0
for q in questions:
    if q["type"] == "unanswerable":
        continue
    for kw in q["keywords"]:
        found_in = []
        for f in q["expected_sources"]:
            cache.setdefault(f, pdf_text(f))
            if kw.lower() in cache[f]:
                found_in.append(f)
        if not found_in:
            problems += 1
            print(f"#{q['id']}: keyword '{kw}' NOT found in {q['expected_sources']}")

print(f"\nDone. {problems} keyword(s) not found.")