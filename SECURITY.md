# Security model and integration guide

## Boundary

This is a single-worker reference implementation for controlled testing. The application trusts the deployment, Python caller, model files, policy, provider, local filesystem and access manifest. It treats HTTP bodies, source documents, and generated text as untrusted. Threats include cross-tenant disclosure, stale answers, instructions in documents, private data in model inputs, unsafe generated text and excessive resource use.

```mermaid
flowchart LR
    HTTP --> Limits --> Input
    Input --> Scope[Server-selected tenant and policy]
    Sources --> Hash[Check allowlist and SHA-256]
    Hash --> Filter[Inspect and redact]
    Filter --> Index[Tenant FAISS snapshot]
    Scope --> Cache[Scoped cache]
    Index --> Search
    Cache -->|miss| Search
    Search --> Evidence[Validate context]
    Evidence --> Model
    Model --> Check[Check output and citations]
    Cache -->|hit| Check
    Check --> Response
```

## Integration

```python
import logging
from pathlib import Path
from app.gateway import Gateway, Policy
from app.main import create_app
from app.middleware import RequestLimits

logging.basicConfig(level=logging.INFO)
gateway = Gateway(Policy(revision="2026-12", sensitive="redact"))
result = gateway.inspect("Write to reader@example.invalid", stage="input")
if result.action in {"allow", "redact"}:
    print(result.text)

api = create_app(Path("data"), tenant="default", gateway=gateway)
# For a separate FastAPI application, install the HTTP controls once
# other_app.add_middleware(RequestLimits, policy=gateway.policy)
```

Call `inspect` at each content boundary in a custom application. Use the returned text, reject blocked values and explicitly decide whether flags require review. Middleware bounds transport and request rate. It leaves application-specific content inspection to the handler. The logger `rag.security` emits JSON messages at INFO with timestamp, stage, reason, risk, action and revision. Route these to a restricted sink. Avoid request-body and provider debug logging.

The default API reads `RAG_POLICY` as a JSON process environment variable. The Pydantic [policy](app/gateway.py) rejects unknown keys, invalid thresholds and schema versions. Use `Policy.model_json_schema()` for its machine-readable schema. Pass `Gateway(Policy(mode="combined"), classify)` with `classify` from `app.detector` for the experimental local classifier. A callable must return a finite score in [0,1]. Detector failure blocks by default. With `fail_closed=false`, failure flags the text and the API can continue after deterministic checks. Model-only and disabled modes are reserved for trusted in-process experiments.

### API authorization

With neither key set, the demo requires a loopback peer, a local host name and a matching origin when supplied. Local processes can ingest. Disable forwarded headers and never put the keyless service behind a proxy. For shared use set both `RAG_READ_KEY` and `RAG_ADMIN_KEY` in the process environment, using independent random values of at least 32 printable non-space ASCII characters. These settings and `RAG_POLICY` are separate from the provider dotenv file. Both keys authorize ask and inspect. Only admin can rebuild. The aliases share the same handlers. Health and API schemas are public. Use TLS and restrict network access. These are per-process credentials with no per-user identity, revocation list or role directory.

### Access manifest

Use a separate authenticated deployment per tenant or bind a preconfigured app instance to each tenant behind a trusted routing layer. The caller supplies the tenant to `create_app`. HTTP tenant fields are rejected. Place an operator-managed `data/access.json` alongside `docs`. Each relative path maps to a tenant and its SHA-256 digest. Example for a trusted, pre-reviewed source in a new deployment directory:

```python
from hashlib import sha256
from pathlib import Path
import json

root = Path("data")
name = "leave-policy.md"
digest = sha256((root / "docs" / name).read_bytes()).hexdigest()
with (root / "access.json").open("x", encoding="utf8") as stream:
    json.dump({name: {"tenant": "example", "sha256": digest}}, stream)
```

Use `create_app(root, tenant="example")` with that manifest. Non-default tenants require the manifest. For a managed default tenant set `RAG_POLICY={"require_manifest":true}` so missing access metadata denies ingestion and invalidates reads. In single-tenant demo mode, absence of the manifest grants the default tenant the whole corpus. Each tenant has a separate snapshot and cache file. Metadata checks precede search, and source changes require reingestion. Policy revisions separate cache keys and invalidate snapshots. Bump the revision after changing the detector, prompt or policy implementation. Review hashes independently before updating the manifest. A digest alone cannot establish authorship or stop a writer with access to both data and metadata.

## Coverage and test evidence

| Concern | Implemented control | Evidence and scope | Mapping |
| --- | --- | --- | --- |
| Direct and indirect instructions, jailbreaks | Normalization, pattern checks, document exclusion, output check | Gateway tests, local marker replay | LLM01, AML.T0051 |
| Sensitive fields and secret literals | Email, US-style IDs and phone patterns, labeled credentials, selected token formats | Synthetic boundary cases and log test | LLM02 |
| Poisoned retrieval | Source hashes, tenant allowlist, document scanning, optional centroid floor | Tamper, quarantine, tenant and outlier tests | LLM04, LLM08 |
| Retrieval and cache isolation | Server-selected scope, revision checks, citation revalidation, blocked input exclusion | Cross-tenant API tests with identical vectors, cache tampering, rebuild tests | LLM08 |
| Prompt disclosure and output handling | Selected disclosure signatures, active markup patterns, citation membership | Output fixtures and simulated provider | LLM07, LLM05 |
| Resource consumption | Peer rate limits, streamed body limit, bounded top-k, provider token maximum, ingestion caps | Request limit and mock-provider budget tests | LLM10 |
| Dependencies | Advisory scans and static analysis | Local scan record and CI definitions | LLM03 |

Mappings are scoped to implemented checks. [OWASP GenAI risks](https://genai.owasp.org/llm-top-10/) · [MITRE ATLAS prompt injection](https://atlas.mitre.org/techniques/AML.T0051)

## Deployment priorities and unresolved limitations

1. **Critical before external exposure.** Require authenticated routing, TLS and operator-only ingestion. Restrict access to both legacy and v1 routes. Run with read-only source and manifest mounts, isolated tenant storage, and a trusted model cache. A process with Python or filesystem write access can change policy, cached answers, vectors or metadata. The benchmark switches are available only to Python callers.
2. **High.** PDF extraction uses a separate interpreter with a ten-second timeout. Linux additionally limits CPU time and address space. Windows has no worker memory cap. The process still has filesystem and network privileges of the service account. Sandbox untrusted files outside the service before ingestion. Enforce edge concurrency, aggregate quotas and request deadlines. Local locks and fixed rate windows cover a single process. Cite membership confirms a source ID, while factual entailment still requires evaluation. Render all returned strings as plain text.
3. **High.** Pattern matching has false positives and misses. It cannot guarantee PII removal, factual integrity or prompt secrecy. The optional classifier is experimental. Keep private data and credentials outside prompts. Restrict outbound traffic and review provider retention before enabling a real endpoint.
4. **Medium.** Profile larger corpora, evaluate multilingual inputs, calibrate against independently reviewed labels, and validate image scans and live model behavior before relying on the results.

Report security issues privately to the repository owner with sanitized reproduction steps and the affected revision. Exclude secrets, real private records and raw production prompts.
