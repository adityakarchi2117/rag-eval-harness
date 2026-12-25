from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, TypeAdapter

from .retrieve import Citation

DEFAULT_THRESHOLD = 0.93


class CachedReply(BaseModel):
    embedding: list[float]
    answer: str
    citations: list[Citation]


@dataclass(frozen=True)
class CacheMatch:
    question: str
    reply: CachedReply
    similarity: float


CacheRecords = dict[str, dict[str, CachedReply]]
RECORDS = TypeAdapter(CacheRecords)


def _unit_vector(embedding: NDArray[np.float32]) -> NDArray[np.float64] | None:
    vector = np.asarray(embedding, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(norm) or norm == 0.0:
        return None
    return vector / norm


class SemanticCache:
    """Keep a small, inspectable cache whose scopes bind replies to an index and request settings."""

    def __init__(self, path: Path, threshold: float = DEFAULT_THRESHOLD) -> None:
        if not -1 <= threshold <= 1:
            raise ValueError("A cosine threshold must be between -1 and 1.")
        self.path = path
        self.threshold = threshold
        self._lock = Lock()

    def _read(self) -> CacheRecords:
        try:
            return RECORDS.validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return {}

    def lookup(self, scope: str, embedding: NDArray[np.float32]) -> CacheMatch | None:
        """Return the closest eligible answer, including exact-threshold matches."""
        query = _unit_vector(embedding)
        if query is None:
            return None
        with self._lock:
            entries = self._read().get(scope, {})

        best = None
        for question, reply in entries.items():
            if len(reply.embedding) != len(query):
                continue
            similarity = float(np.clip(np.dot(query, reply.embedding), -1.0, 1.0))
            if similarity >= self.threshold and (best is None or similarity > best.similarity):
                best = CacheMatch(question, reply, similarity)
        return best

    def store(
        self, scope: str, question: str, embedding: NDArray[np.float32], answer: str, citations: list[Citation]
    ) -> None:
        """Replace the cache snapshot atomically so interrupted writes preserve earlier replies."""
        vector = _unit_vector(embedding)
        if vector is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            records = self._read()
            records.setdefault(scope, {})[question] = CachedReply(
                embedding=vector.tolist(), answer=answer, citations=citations
            )
            temporary = None
            try:
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(RECORDS.dump_json(records))
                temporary.replace(self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def clear(self) -> None:
        """Drop replies and their citations when publishing rebuilt documents."""
        with self._lock:
            self.path.unlink(missing_ok=True)
