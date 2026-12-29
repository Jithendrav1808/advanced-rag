# Advanced RAG: Multi-Document Intelligence System

Ask questions across 10 AI research papers and get answers with file and page citations. Built with LangChain, Gemini and ChromaDB.

## How it works

1. **Ingest:** PDFs are read page by page with PyMuPDF and split into 1000-character chunks with 150-character overlap (747 chunks).
2. **Index:** Chunks are embedded with `gemini-embedding-001` and stored in ChromaDB. Indexing is resumable and waits when it hits rate limits.
3. **Retrieve:** The top 4 chunks are found by vector search. Hybrid search (BM25 + vector with Reciprocal Rank Fusion) is also available.
4. **Answer:** `gemini-3.5-flash-lite` answers using only the retrieved context, and the sources are listed.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GOOGLE_API_KEY=your_key_here
```

The papers are in the `data` folder. Build the index, then ask a question:

```powershell
python rag\ingest.py
python ask.py
```

## Demo

```powershell
python -m streamlit run app.py
```

![Demo screenshot](demo.png)

## Retrieval experiments

Tested on a 45-question benchmark.

| Method | Retrieval | Evidence | Answer accuracy (rescored) |
|---|---|---|---|
| Vector search (default) | 95% | 95% | 95.0% |
| Hybrid (BM25 + vector, RRF) | 98% | 88% | 86.2% |

Hybrid search found the right source more often, but pushed some answer chunks out of the top 4. I also tried a MiniLM reranker and vector-weighted fusion on three failing questions. Neither reliably fixed them, so vector search remains the default.

## Future work

- Contextual retrieval
