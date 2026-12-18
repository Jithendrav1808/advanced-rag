import json
from pathlib import Path

path = Path("eval/questions.json")
qs = json.loads(path.read_text(encoding="utf-8"))
by_id = {q["id"]: q for q in qs}

new = [
    {"id": 33, "type": "single", "question": "How much text data was RoBERTa pretrained on?", "expected_sources": ["roberta.pdf"], "keywords": ["160GB"]},
    {"id": 34, "type": "single", "question": "Which BERT pretraining objective does RoBERTa remove?", "expected_sources": ["roberta.pdf"], "keywords": ["next sentence"]},
    {"id": 35, "type": "single", "question": "What score did RoBERTa reach on the public GLUE leaderboard?", "expected_sources": ["roberta.pdf"], "keywords": ["88.5"]},
    {"id": 36, "type": "single", "question": "What is Sentence-BERT's default pooling strategy for building a sentence embedding?", "expected_sources": ["sentence-bert.pdf"], "keywords": ["mean"]},
    {"id": 37, "type": "single", "question": "How long does BERT need to find the most similar pair among 10,000 sentences, compared with Sentence-BERT?", "expected_sources": ["sentence-bert.pdf"], "keywords": ["65 hours", "5 seconds"]},
    {"id": 38, "type": "single", "question": "What operation does ColBERT use to score a query against a document from their token embeddings?", "expected_sources": ["colbert.pdf"], "keywords": ["MaxSim"]},
    {"id": 39, "type": "single", "question": "What does HyDE generate from a query before retrieval, and which encoder does it use to embed it?", "expected_sources": ["hyde.pdf"], "keywords": ["hypothetical", "Contriever"]},
    {"id": 40, "type": "single", "question": "What special tokens does Self-RAG use to control retrieval and critique its own output?", "expected_sources": ["self-rag.pdf"], "keywords": ["reflection tokens"]},
    {"id": 41, "type": "single", "question": "Which technique lets a model know the order of tokens without recurrence or convolution?", "expected_sources": ["attention-is-all-you-need.pdf"], "keywords": ["positional encoding"]},
    {"id": 42, "type": "single", "question": "What is the purpose of the [SEP] token in BERT's input?", "expected_sources": ["bert.pdf"], "keywords": ["[SEP]"]},
    {"id": 43, "type": "cross", "question": "Which pretrained encoder do both ColBERT and DPR build on?", "expected_sources": ["colbert.pdf", "dense-passage-retrieval.pdf"], "keywords": ["BERT"]},
    {"id": 44, "type": "unanswerable", "question": "How many parameters does the Mamba state space model have?", "expected_sources": [], "keywords": []},
    {"id": 45, "type": "unanswerable", "question": "Who is the current CEO of OpenAI?", "expected_sources": [], "keywords": []},
]

for q in new:
    by_id[q["id"]] = q

qs = [by_id[i] for i in sorted(by_id)]
path.write_text(json.dumps(qs, indent=2), encoding="utf-8")
print(len(qs), "questions saved")