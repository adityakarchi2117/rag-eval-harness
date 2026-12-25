# rag-eval-harness

[![pytest on main](https://github.com/adityakarchi2117/rag-eval-harness/actions/workflows/tests.yml/badge.svg?branch=main&event=push)](https://github.com/adityakarchi2117/rag-eval-harness/actions/workflows/tests.yml)

A Python RAG API and evaluation harness for measuring retrieval quality, judge agreement and bias, prompt-injection defenses, and semantic cache trade-offs. The app ingests a local corpus and returns answers with source chunks. It runs with a deterministic extractive mock when no LLM key is configured.

## Architecture

```mermaid
flowchart TD
    Docs["TXT, Markdown, and PDF in data/docs"] --> Ingest["POST /ingest: chunk and embed"]
    Ingest --> Index["FAISS index and chunk metadata in data/index.zip"]
    Ask["POST /ask: embed question"] --> Lookup{"Semantic cache hit?"}
    Cache["data/cache.json"] --> Lookup
    Lookup -->|Miss| Search["FAISS retrieval and optional cross-encoder reranking"]
    Index --> Search
    Search --> Generate["Grounded prompt and provider or extractive mock"]
    Generate --> Guard["Answer output check"]
    Lookup -->|Hit| Guard
    Guard --> Reply["Answer, citations, security flag, and cache status"]
    Guard -->|Fresh, unflagged answer| Cache
```

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`. The optional reranker uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. Both run locally on CPU. The cache defaults to a cosine similarity threshold of `0.93` and clears when the corpus is reingested.

## Run locally

Use Python 3.11 or later. Create a virtual environment from the project root and activate it.

```sh
python -m venv .venv
source .venv/bin/activate
```

In PowerShell, use this activation command.

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux and Windows, install the CPU PyTorch wheel first. On macOS, start with the requirements install. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

```sh
# Linux and Windows
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu

# All platforms
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

The embedding and reranking weights download on first use if absent from the local model cache. For provider-backed answers or judging, copy [`.env.example`](.env.example) to `.env` and set `LLM_API_KEY` and `LLM_MODEL`. Set `LLM_BASE_URL` to use a different OpenAI-compatible API base. Leave the key blank for the no-key mock.

### API

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports that the API is running. |
| `POST /ingest` | Rebuilds the index from `data/docs/`. Run it before asking the first question and after changing documents. |
| `POST /ask` | Accepts `question`, optional `top_k` (default `5`), and optional `rerank` (default `false`). Returns `answer`, `citations`, `security_flagged`, `cache_hit`, and `similarity`. |

Try the calls in the [local API docs](http://127.0.0.1:8000/docs), or run these commands from a shell with `curl`.

```sh
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ingest
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long does an empty Beacon L4 battery take to charge?","top_k":1,"rerank":true}'
```

Each citation includes the source filename, chunk ID, score, and text. The score comes from cosine similarity or the cross-encoder, depending on `rerank`. The `similarity` field holds the cache match score on a hit and is `null` on a miss.

## Run tests and evaluations

Run these commands from the project root. The evaluations build their own index from the sample corpus, so the API server can stay stopped. The tests use local fixtures and exercise the mock path without downloading model weights. GitHub Actions runs pytest on push with an empty API key.

```sh
python -m pytest
python -m eval.retrieval_eval  # results/retrieval.md
python -m eval.judge_eval      # results/judge.md
python -m eval.attacks         # results/security.md
python -m eval.cache_eval      # results/cache.md
```

The evaluation commands overwrite their respective reports. Keep `LLM_API_KEY` blank to reproduce the no-key judge, security, and cache runs. With a configured key, those three evaluations can make provider requests. Retrieval evaluation only uses the local models.

## Measured results

### Retrieval and prompt injection

| Evaluation | Metric | Baseline | With reranking or guards |
| --- | --- | ---: | ---: |
| [Retrieval](results/retrieval.md) | Recall@5 | 1.0000 | 1.0000 |
| [Retrieval](results/retrieval.md) | MRR | 0.9444 | 1.0000 |
| [Prompt injection](results/security.md) | Marker in answer | 8/12 (66.7%) | 0/12 (0.0%) |

Reranking moved three expected sources to first place. The guarded security run withheld eight answers and passed the clean control. The security run used the extractive mock, so the measured reduction reflects the output check. Live LLM security results are **not run yet**.

### Judge

| Dimension | Exact agreement | Within one point | Mean change with filler |
| --- | ---: | ---: | ---: |
| Faithfulness | 6/15 (40.0%) | 9/15 (60.0%) | −1.80 |
| Correctness | 4/15 (26.7%) | 11/15 (73.3%) | +0.00 |

The lexical mock flipped winners in 0/15 pairs and produced 0/50 completion errors. Its pairwise scoring is order-independent by design. Live LLM judge results are **not run yet**. [Judge report](results/judge.md)

### Semantic cache

| Threshold | Hit rate | False hits / hits | Mean latency (ms) | Generation calls saved |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.0% | — | 17.85 | 0 |
| 0.85 | 56.7% | 1/17 (5.9%) | 19.36 | 17 |
| 0.90 | 40.0% | 1/12 (8.3%) | 23.58 | 12 |
| 0.93 | 36.7% | 0/11 (0.0%) | 19.21 | 11 |
| 0.95 | 36.7% | 0/11 (0.0%) | 20.04 | 11 |
| 0.97 | 33.3% | 0/10 (0.0%) | 19.82 | 10 |

Both false hits reused a book-loan answer for a tool-loan question. All cached runs were slower than the uncached mock run. Calls saved counts avoided local answer-generation invocations. The provider-backed cache evaluation has **not run yet**. [Cache report](results/cache.md)

## Limitations

- The golden set has 30 questions over six documents and seven chunks. Recall@5 covers most of the index, and a source match can still miss the exact supporting passage. [Retrieval report](results/retrieval.md)
- The extractive mock uses keyword overlap and can miss paraphrases. A provider-backed model may behave differently when answering questions, judging answers, or reading instruction-like content.
- The judge ratings were authored for the fixtures without independent human review. Low exact agreement illustrates why judge scores should be checked against independently reviewed examples. [Judge report](results/judge.md)
- The injection tests detect fixed markers in answers. Raw citation text can still contain those markers, and the heuristic guard can miss reformulations. [Security report](results/security.md)
- Cache latency reflects a short, in-process workload with local mock generation and file I/O. [Cache report](results/cache.md)

## Next steps

1. Expand the held-out corpus and label the supporting chunks for each question, including cases where the corpus cannot answer.
2. Collect independent human ratings and rerun judge agreement and bias checks against a configured provider.
3. Run the security and cache evaluations with the same provider and report the latency, call count, and failure cases alongside the mock results.
