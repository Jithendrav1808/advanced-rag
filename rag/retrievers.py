import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from rank_bm25 import BM25Okapi

load_dotenv()

EMBED_MODEL = "models/gemini-embedding-001"
TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_cache = {}


def tokenize(text):
    return TOKEN.findall(text.lower())


def get_db():
    if "db" not in _cache:
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
        _cache["db"] = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    return _cache["db"]


def _bm25():
    if "bm25" not in _cache:
        data = get_db().get(include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m)
                for t, m in zip(data["documents"], data["metadatas"])]
        _cache["docs"] = docs
        _cache["bm25"] = BM25Okapi([tokenize(d.page_content) for d in docs])
    return _cache["bm25"], _cache["docs"]


def _key(d):
    return (d.metadata["source"], d.metadata["page"], d.page_content)


def vector_search(query, k=4):
    return get_db().similarity_search(query, k=k)


def bm25_search(query, k=20):
    bm25, docs = _bm25()
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [docs[i] for i in top if scores[i] > 0]


def rrf(ranked_lists, c=60):
    scores, by_key = {}, {}
    for lst in ranked_lists:
        for rank, d in enumerate(lst):
            key = _key(d)
            by_key[key] = d
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank + 1)
    order = sorted(scores, key=scores.get, reverse=True)
    return [by_key[k] for k in order]


def hybrid_search(query, k=4, pool=20):
    fused = rrf([vector_search(query, k=pool), bm25_search(query, k=pool)])
    return fused[:k]

def hybrid_rerank_search(query, k=4, pool=20):
    if "reranker" not in _cache:
        from sentence_transformers import CrossEncoder
        _cache["reranker"] = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    fused = rrf([vector_search(query, k=pool), bm25_search(query, k=pool)])
    scores = _cache["reranker"].predict([(query, d.page_content) for d in fused])
    order = sorted(range(len(fused)), key=lambda i: scores[i], reverse=True)
    return [fused[i] for i in order[:k]]