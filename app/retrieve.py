from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

from . import embeddings
from .gateway import Gateway
from .ingest import Chunk, CorpusIndex
from .provenance import policy_id

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class Citation(Chunk):
    score: float


@cache
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


def retrieve(
    corpus: CorpusIndex,
    question: str,
    top_k: int = 5,
    rerank: bool = False,
    *,
    tenant: str = "default",
    gateway: Gateway | None = None,
    guarded: bool = True,
    question_vector: NDArray[np.float32] | None = None,
) -> list[Citation]:
    """Search by cosine similarity and optionally rescore a wider candidate set."""
    gateway = gateway or Gateway()
    if corpus.tenant != tenant or corpus.policy != (policy_id(gateway) if guarded else "baseline"):
        raise PermissionError("Unauthorized index")
    if guarded:
        question = gateway.inspect(question).text
        if not question:
            return []
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    candidate_count = min(len(corpus.chunks), top_k * 4 if rerank else top_k)
    if candidate_count == 0:
        return []

    if question_vector is None:
        question_vector = embeddings.embed([question])
    scores, rows = corpus.index.search(question_vector, candidate_count)
    chunks = [corpus.chunks[row] for row in rows[0]]
    if any(corpus.provenance[c.source].tenant != tenant for c in chunks):
        raise PermissionError("Unauthorized chunk")
    if guarded and any(gateway.inspect(c.text, "document").text != c.text for c in chunks):
        raise PermissionError("Rejected context")
    ranking_scores = scores[0]
    if rerank:
        ranking_scores = _reranker().predict([(question, chunk.text) for chunk in chunks])

    citations = [
        Citation(chunk.source, chunk.chunk_id, chunk.text, float(score))
        for chunk, score in zip(chunks, ranking_scores, strict=True)
    ]
    if rerank:
        citations.sort(key=lambda citation: citation.score, reverse=True)
    return citations[:top_k]
