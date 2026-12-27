# rag-eval-harness

[![pytest on main](https://github.com/adityakarchi2117/rag-eval-harness/actions/workflows/tests.yml/badge.svg?branch=main&event=push)](https://github.com/adityakarchi2117/rag-eval-harness/actions/workflows/tests.yml)

A Python AI security gateway, RAG API and evaluation harness for measuring retrieval quality, judge agreement and bias, prompt-injection defenses, and semantic cache trade-offs. The app ingests a local corpus and returns answers with source chunks. It runs with a deterministic extractive mock when no LLM key is configured.

[Security model and integration](SECURITY.md) · [Verification and portfolio bullets](VERIFICATION.md) · [Measurements](results/summary.md) · [Offline dashboard](results/dashboard.html)

## Architecture

```mermaid
flowchart TD
    Docs["TXT, Markdown, and PDF in data/docs"] --> Ingest["POST /ingest · verify tenant, digest and content"]
    Ingest --> Index["Vectors, provenance and chunks in data/index.zip"]
    Ask["POST /ask · limit, inspect and embed"] --> Lookup{"Valid tenant and policy cache hit?"}
    Cache["data/cache.json"] --> Lookup
    Lookup -->|Miss| Search["FAISS retrieval and optional cross-encoder reranking"]
    Index --> Search
    Search --> Generate["Grounded prompt and provider or extractive mock"]
    Generate --> Guard["Check content and citation IDs"]
    Lookup -->|Hit| Guard
    Guard --> Reply["Answer, citations, security flag, and cache status"]
    Guard -->|Fresh, unflagged answer| Cache
```

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`. The optional reranker uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. Both run locally on CPU. The cache defaults to a cosine similarity threshold of `0.93` and clears when the corpus is reingested.

## Run locally

Use Python 3.11. Create a virtual environment from the project root and activate it.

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
# All platforms
python -m pip install --upgrade pip==26.3.1

# Linux and Windows
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# All platforms
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --no-proxy-headers
```

The embedding and reranking weights download on first use if absent from the local model cache. For provider-backed answers or judging, copy [`.env.example`](.env.example) to `.env` and set `LLM_API_KEY` and `LLM_MODEL`. Set `LLM_BASE_URL` to use a different OpenAI-compatible API base. Leave the key blank for the no-key mock.

### API

The examples assume a direct loopback connection without keys. For shared service, set distinct random `RAG_ADMIN_KEY` and `RAG_READ_KEY` process variables before startup, each at least 32 printable non-space ASCII characters. Supply `Authorization: Bearer <key>` on POST requests. Only the admin key can ingest in this mode. Both can ask and inspect. Health, OpenAPI and interactive docs remain public. Keep the keyless demo off proxies. See [deployment boundaries](SECURITY.md).

The versioned routes are `GET /v1/health`, `POST /v1/ingest`, `POST /v1/ask` and `POST /v1/inspect`. The original three routes remain aliases. For inspection, send `{"stage":"input","text":"Email reader@example.invalid"}`. Stages are input, document and output. Results include action, risk, reason and sanitized text. Blocked inspections return empty text. Blocked questions return HTTP 200 with `security_flagged=true`. Invalid JSON or request fields return 422, excessive bodies 413, peer quotas 429, document validation failures 400, access denials 403, unavailable storage or models 503, stale or missing indexes 409, and provider failures 502.

**Migration.** Rebuild prior index snapshots with POST /ingest. This invalidates cached responses. Question bodies now reject extra fields, coercion and top_k outside 1–20. The gateway screens documents before embedding and skips blocked content. The default tenant reads local sources in demo mode. Review [tenant configuration](SECURITY.md) before sharing a deployment.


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

The evaluation commands overwrite their respective reports. Retrieval and cache also export per-query JSON. Run in a sample checkout without data/access.json. Only the six hash-checked fixtures in data/fixtures.json enter these evaluations. Keep `LLM_API_KEY` blank to reproduce the no-key judge, security, and cache runs. With a configured key, those three evaluations can make provider requests. Retrieval evaluation only uses the local models.

### Reproduce the security comparison

```sh
python -m eval.controls --thresholds 0.50 0.65 0.75 --min-recall 0.90 --max-fpr 0.10 --max-leakage 0
python -m eval.benchmark
python -m eval.dashboard
```

Open [dashboard.html](results/dashboard.html) locally with its adjacent files. The first command exports the latest boundary replay as [JSON](results/controls/metrics.json) and [CSV](results/controls/events.csv). The second runs the evaluations with a blank provider key under a new UTC folder in `results/runs/`. The last command pairs the latest pipeline with the boundary replay in its run folder. Older folders without controls use the standalone replay. The four original report paths above hold historical measurements until individually rerun.

`app/` contains the API, gateway, policy, transport middleware, provenance checks, retrieval, cache and provider adapter. `eval/` contains the test scenarios, metrics, bench runner and report renderer. `data/` contains the original corpus and labels. `tests/` holds offline regression tests.

## Measured results

The [latest API replay](results/runs/20261226T135949Z/pipeline.json) used real local retrieval and an extractive mock. P50 and P95 cover benign uncached requests. The ML arm uses a small local text classifier. This comparison uses no live provider.

| Content checks | Marker returned | P50 ms | P95 ms |
| --- | ---: | ---: | ---: |
| Disabled | 8/12 | 22.17 | 24.85 |
| Rules | 0/12 | 27.06 | 30.94 |
| ML | 4/12 | 37.29 | 45.76 |
| Combined | 0/12 | 44.88 | 58.69 |

The mock abstained on 17 of 30 benign requests in every mode. The document checks excluded the eight marked sources in the rules run. The four user-side cases triggered input blocks. [Per-case report](results/runs/20261226T135949Z/security.md)

| Gateway checks | Precision | Recall | F1 | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | 0.963 | 0.963 | 0.963 | 1 | 1 |
| ML at 0.75 | 0.9167 | 0.4074 | 0.5641 | 1 | 16 |
| Combined at 0.75 | 0.931 | 1.0000 | 0.9643 | 2 | 0 |

These are synthetic boundary decisions. The [full threshold sweep](results/summary.md) includes leakage, false-positive and false-negative rates, overhead and individual rule errors. The combined classifier recovered one missed directive and added one false alarm.

| Reliability measure | Measured outcome |
| --- | --- |
| [Retrieval](results/runs/20261226T135949Z/retrieval.md) | Recall@5 stayed at 1.0000. Reranking lifted MRR from 0.9444 to 1.0000. |
| [Mock judge](results/runs/20261226T135949Z/judge.md) | Exact agreement was 40.0% for faithfulness and 26.7% for correctness. Within-one agreement was 60.0% and 73.3%. |
| [Bias checks](results/runs/20261226T135949Z/judge.md) | 0/15 winner flips. Padding changed mean faithfulness by −1.80 points and correctness by +0.00. |
| [Cache at 0.93](results/runs/20261226T135949Z/cache.md) | 6/30 hits, 0/6 wrong substitutions, 6 mock calls saved. Mean latency rose from 26.04 to 32.13 ms. |

## Container and CI

Export both API keys in the calling shell first. Build only from a clean sample checkout. Docker includes the six named fixture paths, so modifying those files changes image contents.

```sh
docker build -t rag-harness .
docker run --rm -e RAG_READ_KEY -e RAG_ADMIN_KEY --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp -v rag-data:/srv/data -v rag-models:/home/harness/models -p 127.0.0.1:8000:8000 rag-harness
```

The Dockerfile specifies UID 10001. Named volumes persist data and models. First use needs model downloads or a prepopulated model volume. The container build and image scan await verification on a Docker host.

The [pytest workflow](.github/workflows/tests.yml) checks the rules arm using repository variables `MIN_RECALL`, `MAX_FPR` and `MAX_LEAKAGE`. The [security workflow](.github/workflows/security.yml) runs static analysis, dependency and secret scanning, a container build and Trivy. See [validation scope](VERIFICATION.md) for locally executed checks.

## Limitations and next steps

The small golden set covers six documents and seven chunks. The lexical mock can reward contradictions, and the authored judge labels lack independent human review. Treat judge scores as fallible estimates. Short local latency runs and fixed marker tests offer limited evidence about real deployments.

Prioritize independently labeled multilingual examples, a larger corpus with passage-level labels, and authorized provider-backed comparisons. See the [threat model and deployment priorities](SECURITY.md) for authentication, file trust and parser isolation requirements.
