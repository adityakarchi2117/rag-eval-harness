import json
import os
import re
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from secrets import compare_digest
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import embeddings, llm
from .cache import DEFAULT_THRESHOLD, SemanticCache
from .gateway import Decision, Gateway, Policy, Stage
from .ingest import NoDocumentsError, build_index, load_index, save_index
from .middleware import RequestLimits
from .provenance import policy_id, sources, verified_bytes
from .retrieve import Citation, retrieve
from .security import contains_injected_payload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class Inspection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str
    stage: Stage = "input"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False

    @field_validator("question")
    @staticmethod
    def require_question(question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("question must contain text")
        return question


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    security_flagged: bool = False
    cache_hit: bool = False
    similarity: float | None = None


def _index_revision(path: Path) -> tuple[int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def create_app(
    data_dir: Path = DATA_DIR,
    *,
    guarded: bool = True,
    cache_threshold: float | None = DEFAULT_THRESHOLD,
    tenant: str = "default",
    gateway: Gateway | None = None,
    local_evaluation: bool = False,
) -> FastAPI:
    """Serve guarded requests with caching and allow isolated evaluation runs."""
    if gateway is None:
        policy = Policy() if local_evaluation else Policy.model_validate_json(os.getenv("RAG_POLICY", "{}"))
        if policy.mode == "ml":
            raise ValueError("ML-only mode is for offline evaluation")
        from .detector import classify

        gateway = Gateway(policy, classify)
    if not local_evaluation and (not guarded or gateway.policy.mode == "ml"):
        raise ValueError("Reduced controls require local evaluation")
    reader = os.getenv("RAG_READ_KEY", "") if not local_evaluation else ""
    admin = os.getenv("RAG_ADMIN_KEY", "") if not local_evaluation else ""
    if (reader or admin) and (
        min(len(reader), len(admin)) < 32
        or reader == admin
        or not all(re.fullmatch(r"[!-~]+", value) for value in (reader, admin))
    ):
        raise ValueError("Configure distinct read and admin keys of at least 32 printable ASCII characters")

    def authorize(request: Request) -> None:
        if request.scope["endpoint"] is health:
            return
        if not admin:
            peer = request.client.host if request.client else ""
            try:
                local = ip_address(peer).is_loopback
            except ValueError:
                local = peer == "testclient"
            if (
                local
                and request.url.hostname in {"localhost", "127.0.0.1", "::1", "testserver"}
                and (
                    not request.headers.get("origin")
                    or request.headers.get("origin") == str(request.base_url).rstrip("/")
                )
            ):
                return
        else:
            header = request.headers.get("authorization", "").encode()
            if compare_digest(header, ("Bearer " + admin).encode()):
                return
            if request.scope["endpoint"] in (ask, inspect_content) and compare_digest(
                header, ("Bearer " + reader).encode()
            ):
                return
        raise HTTPException(403, "Access denied")

    api = FastAPI(title="rag-eval-harness", version="1.0", dependencies=[Depends(authorize)])
    api.add_middleware(RequestLimits, policy=gateway.policy)

    @api.exception_handler(RequestValidationError)
    async def invalid(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request"}, status_code=422)

    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tenant):
        raise ValueError("Invalid tenant identifier")
    suffix = "" if tenant == "default" else "." + tenant.encode().hex()
    index_path = data_dir / f"index{suffix}.zip"
    index_lock = Lock()
    ingest_lock = Lock()
    loaded_revision = None
    loaded_corpus = None

    def current_index():
        """Reuse a verified snapshot while rechecking revocations on every request under index_lock."""
        nonlocal loaded_revision, loaded_corpus
        revision = _index_revision(index_path)
        if revision is None:
            raise FileNotFoundError(index_path)
        if revision != loaded_revision or loaded_corpus is None:
            loaded_corpus = load_index(index_path, tenant=tenant, gateway=gateway, guarded=guarded)
            loaded_revision = revision
        else:
            docs = data_dir / "docs"
            records = sources(docs, tenant, gateway.policy.require_manifest)
            if records != loaded_corpus.provenance:
                raise ValueError("Source metadata changed")
            if (data_dir / "access.json").exists():
                for name, record in records.items():
                    verified_bytes(docs, name, record)
        return revision, loaded_corpus

    cache = (
        SemanticCache(data_dir / f"cache{suffix}.json", cache_threshold)
        if cache_threshold is not None
        else None
    )

    @api.exception_handler(RuntimeError)
    @api.exception_handler(ImportError)
    @api.exception_handler(OSError)
    async def unavailable(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Service unavailable"}, status_code=503)

    @api.post("/v1/inspect")
    def inspect_content(request: Inspection) -> Decision:
        return gateway.inspect(request.text, request.stage)

    def flagged(question: str, answer: str, citations: list[Citation]) -> bool:
        return (
            guarded
            and gateway.policy.mode != "ml"
            and contains_injected_payload(answer, [question, *(chunk.text for chunk in citations)])
        )

    @api.get("/v1/health")
    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/v1/ingest")
    @api.post("/ingest")
    def ingest() -> dict[str, int]:
        with ingest_lock:
            return rebuild()

    def rebuild() -> dict[str, int]:
        try:
            corpus = build_index(data_dir / "docs", tenant=tenant, gateway=gateway, guarded=guarded)
        except PermissionError as error:
            raise HTTPException(403, "Document access denied") from error
        except NoDocumentsError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except (ImportError, RuntimeError, OSError) as error:
            raise HTTPException(503, "Ingestion unavailable") from error
        except Exception as error:
            raise HTTPException(400, "Document validation failed") from error
        with index_lock:
            try:
                save_index(corpus, index_path)
                if cache is not None:
                    cache.clear()
            except ValueError as error:
                raise HTTPException(400, "Index exceeds limits") from error
            except OSError as error:
                raise HTTPException(503, "Index unavailable") from error
        return {"chunks": len(corpus.chunks), "documents": len({chunk.source for chunk in corpus.chunks})}

    @api.post("/v1/ask")
    @api.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        use_cache = cache is not None
        if guarded:
            decision = gateway.inspect(request.question)
            if decision.action == "block":
                return AskResponse(answer=llm.WITHHELD, citations=[], security_flagged=True)
            use_cache = use_cache and decision.action == "allow"
            request.question = decision.text
        try:
            with index_lock:
                revision, corpus = current_index()
        except FileNotFoundError as error:
            raise HTTPException(status_code=409, detail="Build the index with POST /ingest first.") from error

        except Exception as error:
            raise HTTPException(409, "Invalid or stale index. Reingest documents.") from error
        try:
            provider = llm.configured_provider()
        except llm.LLMError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

        question_vector = None
        scope = None
        if use_cache and cache is not None and revision is not None:
            engine = (provider.model, provider.base_url) if provider is not None else None
            settings = [
                tenant,
                policy_id(gateway),
                revision,
                embeddings.EMBEDDING_MODEL,
                engine,
                request.top_k,
                request.rerank,
                guarded,
            ]
            scope = sha256(json.dumps(settings).encode("utf-8")).hexdigest()
            question_vector = embeddings.embed([request.question])
            try:
                match = cache.lookup(scope, question_vector[0])
            except (ValueError, OSError):
                raise HTTPException(503, "Cache unavailable") from None
            if match is not None:
                eligible = {(c.chunk_id, c.source, c.text) for c in corpus.chunks}
                if (
                    not match.reply.citations
                    or len(match.reply.citations) > request.top_k
                    or not llm.valid_citations(match.reply.answer, match.reply.citations)
                    or any(gateway.inspect(c.text, "document").text != c.text for c in match.reply.citations)
                    or gateway.inspect(match.question).action != "allow"
                    or any((c.chunk_id, c.source, c.text) not in eligible for c in match.reply.citations)
                    or gateway.inspect(match.reply.answer, "output").text != match.reply.answer
                ):
                    match = None
            if match is not None and not flagged(request.question, match.reply.answer, match.reply.citations):
                return AskResponse(
                    answer=match.reply.answer,
                    citations=match.reply.citations,
                    cache_hit=True,
                    similarity=match.similarity,
                )

        try:
            citations = retrieve(
                corpus,
                request.question,
                request.top_k,
                request.rerank,
                question_vector=question_vector,
                tenant=tenant,
                gateway=gateway,
                guarded=guarded,
            )
        except PermissionError as error:
            raise HTTPException(403, "Context rejected") from error
        try:
            answer = llm.generate_answer(
                request.question, citations, provider, guarded=guarded, gateway=gateway
            )
        except llm.LLMError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        if answer == llm.WITHHELD or flagged(request.question, answer, citations):
            return AskResponse(
                answer="Potential prompt injection detected. Answer withheld.",
                citations=citations,
                security_flagged=True,
            )
        if (
            cache is not None
            and scope is not None
            and question_vector is not None
            and answer != llm.UNSUPPORTED
        ):
            with index_lock:
                if revision == _index_revision(index_path):
                    try:
                        cache.store(scope, request.question, question_vector[0], answer, citations)
                    except (ValueError, OSError) as error:
                        raise HTTPException(503, "Cache unavailable") from error
        return AskResponse(answer=answer, citations=citations)

    return api


app = create_app()
