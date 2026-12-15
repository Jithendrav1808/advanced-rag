import json
from pathlib import Path

path = Path("eval/questions.json")
qs = json.loads(path.read_text(encoding="utf-8"))
by_id = {q["id"]: q for q in qs}

new = [
    {"id": 21, "type": "single", "question": "What value of label smoothing was used when training the Transformer?", "expected_sources": ["attention-is-all-you-need.pdf"], "keywords": ["0.1"]},
    {"id": 22, "type": "single", "question": "How many warmup steps does the Transformer learning rate schedule use?", "expected_sources": ["attention-is-all-you-need.pdf"], "keywords": ["4000"]},
    {"id": 23, "type": "single", "question": "What GPUs were used to train the base Transformer models?", "expected_sources": ["attention-is-all-you-need.pdf"], "keywords": ["P100"]},
    {"id": 24, "type": "single", "question": "What is the inner-layer dimensionality of the feed-forward networks in the Transformer?", "expected_sources": ["attention-is-all-you-need.pdf"], "keywords": ["2048"]},
    {"id": 25, "type": "single", "question": "What size vocabulary does BERT use?", "expected_sources": ["bert.pdf"], "keywords": ["30,000"]},
    {"id": 26, "type": "single", "question": "What are the hidden size and parameter count of BERT-LARGE?", "expected_sources": ["bert.pdf"], "keywords": ["1024", "340M"]},
    {"id": 27, "type": "single", "question": "What similarity function does DPR use between question and passage vectors?", "expected_sources": ["dense-passage-retrieval.pdf"], "keywords": ["dot product"]},
    {"id": 28, "type": "single", "question": "Which library does DPR use to index passage vectors for fast search?", "expected_sources": ["dense-passage-retrieval.pdf"], "keywords": ["FAISS"]},
    {"id": 29, "type": "single", "question": "Which Wikipedia dump does the RAG paper use as its knowledge source?", "expected_sources": ["rag-original-paper.pdf"], "keywords": ["December 2018"]},
    {"id": 30, "type": "single", "question": "What shape does the performance curve take as the answer position changes in the context?", "expected_sources": ["lost-in-the-middle.pdf"], "keywords": ["U-shaped"]},
    {"id": 31, "type": "single", "question": "What kind of keys and values does the key-value retrieval task use?", "expected_sources": ["lost-in-the-middle.pdf"], "keywords": ["UUID"]},
    {"id": 32, "type": "cross", "question": "How many encoder layers does the original Transformer use, and how many layers does BERT-BASE have?", "expected_sources": ["attention-is-all-you-need.pdf", "bert.pdf"], "keywords": ["6", "12"]},
]

for q in new:
    by_id[q["id"]] = q
by_id[9]["keywords"] = ["9%", "19%"]

qs = [by_id[i] for i in sorted(by_id)]
path.write_text(json.dumps(qs, indent=2), encoding="utf-8")
print(len(qs), "questions saved")