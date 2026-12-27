# Retrieval evaluation

Evaluated 30 labeled questions against 6 documents (7 chunks).
Embeddings used `sentence-transformers/all-MiniLM-L6-v2`. Reranking used `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Recall@5 counts whether any chunk from the expected source appears in the first five results. MRR averages the reciprocal rank of the first matching chunk across the full ranking. Multiple chunks from the same source occupy separate positions.

| Reranking | Recall@5 | MRR | Top-5 misses |
| --- | ---: | ---: | ---: |
| Off | 1.0000 | 0.9444 | 0 |
| On | 1.0000 | 1.0000 | 0 |

The top five cover most of this small index, so Recall@5 has limited room to distinguish runs.

## Per-question failures

Questions appear here when the expected source failed to rank first in either mode. Ranks above five and missing sources count as top-5 misses.

| ID | Question | Expected source | Off rank | Off first source | On rank | On first source |
| --- | --- | --- | ---: | --- | ---: | --- |
| q01 | What is the yearly vacation allowance for a full-time employee? | `leave-policy.md` | 2 | `travel-policy.md` | 1 | `leave-policy.md` |
| q09 | I returned from a work trip 10 days ago. Do I still have time to file my expenses? | `travel-policy.md` | 3 | `returns-faq.md` | 1 | `travel-policy.md` |
| q22 | What do I need to show to get a free borrowing card as a local resident? | `library-faq.txt` | 2 | `travel-policy.md` | 1 | `library-faq.txt` |
