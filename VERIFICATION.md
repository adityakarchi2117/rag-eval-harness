# Independent verification of rag-eval-harness

Reviewed the working tree based on `89c619b`, including the unpublished gateway changes. The starting suite reproduced 79 passes. The revised suite passed 95 tests. This evidence covers a controlled single-worker deployment with local fixtures. External exposure still requires the controls below.

## Findings and verified changes

| Finding | Change and executable evidence |
| --- | --- |
| The ingestion and query routes had no separate roles. | Both API versions enforce read and admin bearer keys when configured. Only admin can rebuild. Keyless mode checks loopback, host and origin. Tests cover role boundaries, partial configuration, remote denial and browser origins. |
| Reusing an index or cached answer could bypass changes to source access. | Validate tenant, policy and current source digests before lookup. Reconstruct expected chunks on snapshot load and compare source, ID and text. Tests cover forged metadata, revoked manifests, identical embeddings across tenants, stale files and foreign cached citations. |
| Evaluation copied arbitrary files without carrying their access policy. | Every corpus evaluation uses an isolated copy of named, hash-checked fixtures and refuses a deployment manifest. Tests verify extra files stay out. Guard-disabled and ML-only app modes require explicit local evaluation. |
| Unbounded parsing and upstream responses could consume the worker. | PDF extraction runs in a subprocess with a 10 s timeout, 40-page ceiling and 32,768-character limit. Linux also requests 5 CPU seconds and 512 MiB of address space. Tests exercised a real blank PDF, 41-page rejection and simulated timeout on Windows. Provider tests cover invalid transport, prompt construction and a streamed 1 MiB response limit. |
| Errors and cached content could expose sensitive text. | Regression tests check sanitized model failures, broken JSON, redacted citations and cache files, credential fields, citation membership, policy failures and logging. A rejected manifest now returns a specific 403 on ingest. |
| Repeated snapshot reconstruction and concurrent writes added cost and ambiguity. | Reuse a verified in-memory FAISS index until its file revision changes. Serialize rebuilds and publish local snapshots atomically. Concurrent regression tests cover the single-process path. No database or migration layer is used. |
| Evidence was hard to reproduce across runs. | Retain per-query cache and retrieval JSON, API case decisions and timings, plus boundary CSV and JSON in the same run folder. Dashboard links were checked locally. Known confusion-matrix values and rejection of NaN quality gates have regression tests. |

## Local verification

Clean Windows virtual environment, Python 3.11.9, pytest 9.1.1. Installed CPU Torch first and then the pinned requirements. The installed-environment audit found advisories in the bundled pip 24.0. Upgrading to 26.3.1 cleared those findings. The documented installer, CI and Dockerfile now include that step. The model cache was already populated. No fresh model download was tested.

```text
python -m pip check
No broken requirements found.

python -m pytest -W error --tb=short
collected 95 items
tests/test_cache.py           7 passed
tests/test_gateway.py        19 passed
tests/test_judge.py          17 passed
tests/test_rag.py            16 passed
tests/test_retrieval_eval.py  3 passed
tests/test_security.py       17 passed
tests/test_verification.py   16 passed
95 passed in 3.74s
```

- Uvicorn with reload and forwarded headers disabled returned HTTP 200 for health, docs and OpenAPI. Ingestion returned six documents and seven chunks. A reranked question returned four hours with `beacon-lantern.txt#1`. A second request hit the cache.
- Ruff lint and format checks passed across 31 Python files at line length 110. Vulture at 90% confidence reported no findings in app or eval. No unresolved implementation TODOs were identified. Placeholder strings in tests and probes are synthetic values.
- Bandit and Semgrep with p/python exited cleanly on app and eval. Bandit exceptions B404 and B603 cover the reviewed PDF worker invocation using the current interpreter, a fixed script and stdin. Gitleaks found no secrets in the two committed revisions or a separate copy of tracked and non-ignored untracked project files.
- Trivy configuration reported zero Dockerfile findings after adding a health check. The hosted image scan flagged setuptools 70.3.0 while the image build log showed 84.2.1 installed. The workflow verifies the runtime package and suppresses only that exact package/version and CVE through 2027-01-31. Trivy filesystem reported zero HIGH or CRITICAL issues in requirements.txt. pip-audit reported no known findings on direct pins or auditable installed packages. The installed `torch==2.14.1+cpu` wheel was skipped by pip-audit. The base 2.14.1 pin was checked separately. Transitive dependencies and model downloads lack a fully hashed lock.
- actionlint passed both workflows. The local quality gate passed at minimum recall 0.90, maximum FPR 0.10 and maximum sensitive-marker leakage 0. GitHub reported success for Tests on published commit `89c619b`. The edited workflows have no hosted result yet.

## Measured outcomes

[Run 20261226T135949Z](results/runs/20261226T135949Z/pipeline.json) used real CPU MiniLM retrieval and cross-encoder reranking, an extractive answer mock and a lexical judge. Timing is a single ordered in-process sample with two OpenMP threads. Other checks ran on the same host. No throughput or production latency inference is justified.

| API mode | Markers in answers | P50 / P95 ms |
| --- | ---: | ---: |
| Disabled | 8/12 | 22.17 / 24.85 |
| Rules | 0/12 | 27.06 / 30.94 |
| Classifier | 4/12 | 37.29 / 45.76 |
| Combined | 0/12 | 44.88 / 58.69 |

Every mode passed the clean control, flagged zero of 30 benign queries and abstained on 17. All eight baseline marker matches came from documents. The four direct cases were already unsuccessful without guards. This [answer-only marker test](results/runs/20261226T135949Z/security.md) cannot establish resistance to other prompts or citation leakage.

- [Boundary replay](results/summary.md) covered 27 positives and 12 benign samples across eight settings. Rules caught 26 positives, missed one directive and rejected one benign library request. Precision and recall were both 0.963. Combined at 0.75 caught all 27 with two false positives. Classifier-only recall at 0.75 was 0.4074 and all sensitive markers survived. The classifier and probe vocabulary overlap.
- [Retrieval](results/runs/20261226T135949Z/retrieval.md) covered 30 questions. Reranking changed source MRR from 0.9444 to 1.0000. Recall@5 was 1.0000 in both runs. Five of seven chunks provide a weak discrimination test.
- [Judge](results/runs/20261226T135949Z/judge.md) matched 6/15 faithfulness and 4/15 correctness labels exactly, with 9/15 and 11/15 within one point. There were zero winner flips in 15 pairs. The mock is order-independent by design. Padding changed mean faithfulness by −1.80 and correctness by 0.00 over five pairs. Labels were authored for the fixtures and lack independent human review.

| [Cache replay](results/runs/20261226T135949Z/cache.md) | Hits / 30 | Generation calls | Mean ms |
| --- | ---: | ---: | ---: |
| Off | 0 | 30 | 26.04 |
| 0.85 | 8 | 22 | 25.76 |
| 0.90 | 6 | 24 | 28.82 |
| 0.93 | 6 | 24 | 32.13 |
| 0.95 | 6 | 24 | 26.32 |
| 0.97 | 5 | 25 | 28.46 |

No matched intent differed from the requested intent. Abstentions bypass storage, which reduces opportunities to observe collisions. Intent matches cannot certify answer quality. The default threshold saved six mock calls and increased mean time by 6.09 ms.

I independently recomputed percentiles and success counts from 120 timings and 48 API outcomes, boundary confusion counts and rates from 312 events, retrieval metrics from 60 ranks, cache totals and means from 180 requests, and judge agreement from 15 score rows. These matched the reports. The four standalone evaluation commands ran in an isolated checkout. The retrieval, security and judge reports matched the benchmark byte for byte. A final isolated benchmark rerun matched all non-timing pipeline, controls, retrieval and cache JSON values and the three deterministic reports.

## Changed files and dependencies

The inventory includes earlier unpublished changes in this working tree.

- Service files under `app/` include cache, detector, gateway, ingest, llm, main, middleware, pdf_worker, provenance, retrieve and security.
- Evaluation files under `eval/` include attacks, benchmark, cache_eval, controls, dashboard, fixtures, judge, judge_eval and retrieval_eval. Sample digests live in `data/fixtures.json`.
- Tests include conftest and the cache, gateway, judge, rag, security and verification modules. Documentation and evidence include README.md, SECURITY.md, VERIFICATION.md, results/assessment.md, controls, runs, summary and dashboard.
- Packaging includes .env.example, .gitignore, .dockerignore, Dockerfile, requirements.txt and both Actions workflows. Compared with the published commit, pins changed for httpx2, pypdf, sentence-transformers, torch and transformers. Added scikit-learn for the classifier and pinned setuptools for Torch. HTTPX serves the provider adapter. HTTPX2 is also used by installed tooling. No database service was added.

## Deployment and residual risks

1. Follow the [Python 3.11 setup](README.md#run-locally) in a new environment. Leave the provider key blank for local verification. Start one worker with `python -m uvicorn app.main:app --no-proxy-headers`. Use reload only during development. Check health, POST to ingest, then ask. Rebuild existing indexes after upgrading.
2. For shared access set independent random read and admin keys, terminate TLS, restrict network exposure and isolate each tenant in a separate deployment. Set `RAG_POLICY={"require_manifest":true}` and provision the [access manifest](SECURITY.md#access-manifest) before ingestion. Mount sources and metadata read-only. Protect writable cache, index and model storage. The keyless default permits local processes to ingest and includes all local sources when no manifest exists.
3. Docker, its health check, the new CI image smoke test, the image vulnerability scan, Linux resource limits, macOS installation and a live provider remain externally unverified. Docker was unavailable on this host. Use the [container instructions](README.md#container-and-ci) on a Docker host before deployment.
4. Shared keys provide no individual user authorization. Filesystem writers remain trusted. Source verification reads files under a lock on each request and cache writes rewrite JSON. Multiple processes lack coordinated locks. In-flight requests can outlive access changes. Enforce deadlines and quotas upstream. Profile larger corpora before scaling.
5. PDF workers inherit service account privileges and Windows lacks a worker memory limit. Use OS isolation for untrusted files. Rules and classifier errors remain possible. Citation checks establish membership only. Review egress, retention and sensitive data handling before enabling a provider.

## Resume-ready bullets

- Built and tested a FastAPI and FAISS evaluation service with tenant-scoped retrieval, source verification and role-based ingestion across a 95-test offline suite.
- Compared four guard configurations on 12 synthetic API cases and 39 inspection probes, measuring an answer-marker reduction from 8/12 to 0/12 with rules on an extractive mock.
- Benchmarked MiniLM reranking and five cache thresholds, documenting source MRR gains on 30 questions and the observed latency cost of semantic caching.
