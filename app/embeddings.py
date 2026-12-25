from collections.abc import Sequence
from functools import cache

import numpy as np
from numpy.typing import NDArray

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@cache
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed(texts: Sequence[str]) -> NDArray[np.float32]:
    """Normalize embeddings so FAISS inner products give cosine similarity."""
    vectors = _model().encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)
