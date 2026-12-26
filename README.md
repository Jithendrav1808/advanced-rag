## Retrieval experiments

| Method | Retrieval | Evidence | Answer accuracy (rescored) |
|---|---|---|---|
| Vector search (default) | 95% | 95% | 95.0% |
| Hybrid (BM25 + vector, RRF) | 98% | 88% | 86.2% |

I also tried a MiniLM reranker and vector-weighted fusion on three failing questions. Neither reliably fixed them, so vector search remains the default.