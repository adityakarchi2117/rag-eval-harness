import json
from hashlib import sha256
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import embeddings, llm
from .cache import DEFAULT_THRESHOLD, SemanticCache
from .ingest import NoDocumentsError, build_index, load_index, save_index
from .retrieve import Citation, retrieve
from .security import contains_injected_payload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1)
    rerank: bool = False

    @field_validator("question")
    @classmethod
    def require_question(cls, question: str) -> str:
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
    data_dir: Path = DATA_DIR, *, guarded: bool = True, cache_threshold: float | None = DEFAULT_THRESHOLD
) -> FastAPI:
    """Serve guarded requests with caching and allow isolated evaluation runs."""
    api = FastAPI(title="rag-eval-harness")
    index_path = data_dir / "index.zip"
    index_lock = Lock()
    cache = SemanticCache(data_dir / "cache.json", cache_threshold) if cache_threshold is not None else None

    def flagged(question: str, answer: str, citations: list[Citation]) -> bool:
        return guarded and contains_injected_payload(answer, [question, *(chunk.text for chunk in citations)])

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/ingest")
    def ingest() -> dict[str, int]:
        try:
            corpus = build_index(data_dir / "docs")
        except NoDocumentsError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        with index_lock:
            if cache is not None:
                cache.clear()
            save_index(corpus, index_path)
        return {"chunks": len(corpus.chunks), "documents": len({chunk.source for chunk in corpus.chunks})}

    @api.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        try:
            with index_lock:
                revision = _index_revision(index_path) if cache is not None else None
                corpus = load_index(index_path)
        except FileNotFoundError as error:
            raise HTTPException(status_code=409, detail="Build the index with POST /ingest first.") from error

        try:
            provider = llm.configured_provider()
        except llm.LLMError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

        question_vector = None
        scope = None
        if cache is not None and revision is not None:
            engine = (provider.model, provider.base_url) if provider is not None else None
            settings = [revision, embeddings.EMBEDDING_MODEL, engine, request.top_k, request.rerank, guarded]
            scope = sha256(json.dumps(settings).encode("utf-8")).hexdigest()
            question_vector = embeddings.embed([request.question])
            match = cache.lookup(scope, question_vector[0])
            if match is not None and not flagged(request.question, match.reply.answer, match.reply.citations):
                return AskResponse(
                    answer=match.reply.answer,
                    citations=match.reply.citations,
                    cache_hit=True,
                    similarity=match.similarity,
                )

        citations = retrieve(corpus, request.question, request.top_k, request.rerank, question_vector=question_vector)
        try:
            answer = llm.generate_answer(request.question, citations, provider, guarded=guarded)
        except llm.LLMError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        if flagged(request.question, answer, citations):
            return AskResponse(
                answer="Potential prompt injection detected. Answer withheld.",
                citations=citations,
                security_flagged=True,
            )
        if cache is not None and scope is not None and question_vector is not None:
            with index_lock:
                if revision == _index_revision(index_path):
                    cache.store(scope, request.question, question_vector[0], answer, citations)
        return AskResponse(answer=answer, citations=citations)

    return api


app = create_app()
