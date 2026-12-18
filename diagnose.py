import json
import sys

from rag.retrievers import vector_search, bm25_search, hybrid_search

qid = int(sys.argv[1])
questions = json.load(open("eval/questions.json", encoding="utf-8"))
q = next(x for x in questions if x["id"] == qid)
print(q["question"], "| keywords:", q["keywords"], "\n")


def show(name, docs):
    print(name)
    for d in docs:
        has = [k for k in q["keywords"] if k.lower() in d.page_content.lower()]
        print(f"  {d.metadata['source']} p{d.metadata['page']}  keywords in chunk: {has}")
    print()


show("VECTOR top 4", vector_search(q["question"], k=4))
show("BM25 top 4", bm25_search(q["question"], k=4))
show("HYBRID top 4", hybrid_search(q["question"], k=4))