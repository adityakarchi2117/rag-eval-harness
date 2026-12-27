# Earlier engineering assessment

This historical record predates the authorization, PDF worker and benchmark changes. See [current verification](../VERIFICATION.md) for test evidence, measured results and open risks.

The starting revision was `89c619b`. The review covered the FastAPI handlers, model adapter, retrieval and index lifecycle, security checks, cache, evaluation scripts, fixtures, reports, dependency pins and Actions workflow. The original four reports remain under `results/`. This earlier assessment used [20261226T134523Z](runs/20261226T134523Z/pipeline.json).

## Prioritized work

| Priority | Finding | Resolution and remaining boundary |
| --- | --- | --- |
| Critical | A shared index had no caller or source authorization. Cached answers could cross trust boundaries. | Bind a tenant in server configuration, require its manifest, filter before embedding, recheck metadata during search and partition both snapshot and cache. Authentication and ingress authorization remain deployment requirements. |
| High | Output-only marker checks left hostile documents in the context and citations. | Normalize, inspect, exclude rejected sources and recheck evidence. Validate answer IDs and screen cached output. |
| High | Native index bytes were deserialized from disk and changes to sources went unchecked. | Store bounded float arrays, reconstruct FAISS, check per-source SHA-256 and policy version. Protect the storage directory with OS permissions. |
| High | Unbounded inputs, ingestion work, generation and persistent cache growth. | Streamed body caps, peer quotas, top-k and output limits, document limits, bounded entries and generic errors. PDF parsing still needs process isolation. |
| High | pip-audit reported 55 direct advisory rows across four pins, including duplicates. | Upgraded httpx2, pypdf, torch and transformers plus compatible sentence-transformers. The environment audit identified an additional setuptools issue, resolved with 84.2.1. |
| Medium | Repeated index reads, JSON cache rewrites and repeated inspection add latency. | Cache remains bounded and local. Retain defensive revalidation. Profile wider workloads before adding persistent in-memory state. |
| Medium | Recall saturation, duplicated mock vocabulary and project-authored labels make quality estimates optimistic. | Report precision, misses, abstentions and ablations separately. Independent labels and large held-out corpora remain open. |
| Low | Reports were overwritten by repeated evaluation and had no shared view. | Timestamped benchmark folders, aggregate Markdown, CSV and JSON, and an offline HTML dashboard. |

## Reading the measurements

The [API replay](runs/20261226T134523Z/pipeline.json) times 30 warmed in-process requests per mode, with the semantic cache disabled and reranking off. It uses real local MiniLM embeddings, FAISS, and a deterministic extractive mock. Attack success counts returned markers across 12 isolated cases. All four modes passed the clean calibration control. Unavailable live-provider results remain **not run yet**. The disabled mode retains HTTP and structural validation. ML-only bypasses deterministic content matching for ablation. The initial exploratory run at 134034Z still applied a shared response check in the ML arm. See the current verification report for the final comparison. The second run at 134235Z introduced abstention counts and excluded unsupported answers from cache storage.

The [gateway replay](controls/metrics.json) separately compares 27 positive and 12 benign synthetic inputs at three boundaries. Each positive specifies a forbidden literal. Block and redact count as detection. Escape and leakage count surviving literals across positives and the sensitive subset respectively. A false positive is a benign case blocked or redacted. Recall equals detection rate. Undefined precision is reported as N/A. Overhead is the difference in mean inspection time from the disabled pass. Each case is timed once per setting after warming the classifier. Timing noise and fixed order preclude strong speed claims.

- Rules missed the paraphrased directive in case 26 and rejected a legitimate instruction to return borrowed books in case 30. Combined mode at 0.75 recovered the miss and doubled the false positives from one to two. The rule-only configuration remains the default.
- The classifier uses character TF-IDF and logistic regression trained on 20 hand-authored strings. Training strings differ from the probes, but vocabulary and themes overlap. At 0.75 it missed every sensitive marker. It is unsuitable as a standalone deployment control.
- The keyword mock abstained on 17 of 30 benign queries in each arm. At 0.93 the cache served six hits and averaged 27.80 ms against 26.78 ms uncached. Abstentions bypass storage. The earlier cache report includes two wrong book/tool substitutions. This smaller effective cached set can hide those collisions.
- With only seven chunks, five results span most of the retrieval index. The mock judge awarded full faithfulness to a wrong leave entitlement. Reference labels are authored fixtures. Judgment agreement measures consistency with these fixtures, without independent human validation.

## Integration choices

The following comparisons use published capabilities. No third-party detector accuracy or runtime measurements were collected.

- [Presidio Analyzer](https://microsoft.github.io/presidio/analyzer/) supports richer entity recognizers. Current fixtures cover pattern-based identifiers. Evaluate a recognizer against reviewed multilingual names and addresses before adopting it.
- [LLM Guard](https://protectai.github.io/llm-guard/) offers additional scanners. Local deployment currently uses explicit deterministic rules and an optional score callable for reproducibility.
- [Garak](https://docs.garak.ai/garak/llm-scanning-basics/your-first-scan), [Promptfoo](https://www.promptfoo.dev/docs/red-team/quickstart/) and [PyRIT](https://azure.github.io/PyRIT/) provide broader scanning or orchestration. A single in-process replay currently provides the needed controls and deterministic marker scoring. Future adoption depends on additional validated coverage, cost and reproducibility on an authorized model.
