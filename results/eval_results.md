Evaluated on 30 held-out test cases (odd-numbered cases; weights were tuned on the even ones).
Embeddings: `st:sentence-transformers/all-MiniLM-L6-v2` · Extractor: `rules`

| System | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 only (keywords) | 0.783 | 0.556 | 0.630 |
| Embeddings only (meaning) | 0.675 | 0.488 | 0.580 |
| Hybrid (BM25 + embeddings, RRF) | 0.728 | 0.545 | 0.626 |
| Hybrid + scoring (default weights) | 0.881 | 0.818 | 0.795 |
| Hybrid + scoring (tuned weights) | 0.947 | 0.858 | 0.871 |

Tuned weights: semantic=0.25, role=0.15, skills=0.15, location=0.15, experience=0.30
