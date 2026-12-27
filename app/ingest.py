import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import faiss
import numpy as np

from . import embeddings
from .gateway import Gateway
from .provenance import Source, document_text, policy_id, sources, verified_bytes


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: str
    text: str


@dataclass(frozen=True)
class CorpusIndex:
    index: faiss.Index
    chunks: tuple[Chunk, ...]
    tenant: str
    provenance: dict[str, Source]
    policy: str


class NoDocumentsError(ValueError):
    """An empty corpus cannot supply embeddings for a new index."""


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list[str]:
    """Keep boundary context while preserving the source text inside each window."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")

    words = list(re.finditer(r"\S+", text))
    chunks = []
    for start in range(0, len(words), chunk_size - overlap):
        end = min(start + chunk_size, len(words))
        chunks.append(text[words[start].start() : words[end - 1].end()])
        if end == len(words):
            break
    return chunks


def build_index(
    docs_dir: Path, *, tenant: str = "default", gateway: Gateway | None = None, guarded: bool = True
) -> CorpusIndex:
    """Quarantine suspicious sources before indexing or sending text to a model."""
    gateway = gateway or Gateway()
    records = sources(docs_dir, tenant, gateway.policy.require_manifest)
    chunks = _verified_chunks(docs_dir, records, gateway, guarded)
    vectors = embeddings.embed([chunk.text for chunk in chunks])
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embeddings")
    floor = gateway.policy.anomaly_floor
    if floor is not None:
        centroid = vectors.mean(axis=0)
        if np.any(vectors @ centroid < floor * np.linalg.norm(centroid)):
            raise ValueError("Embedding outlier")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return CorpusIndex(index, tuple(chunks), tenant, records, policy_id(gateway) if guarded else "baseline")


def _verified_chunks(
    docs_dir: Path, records: dict[str, Source], gateway: Gateway, guarded: bool
) -> list[Chunk]:
    if len(records) > 256:
        raise ValueError("Too many sources")
    chunks = []
    total = 0
    for source, record in records.items():
        raw = verified_bytes(docs_dir, source, record)
        total += len(raw)
        if total > 16_000_000:
            raise ValueError("Corpus exceeds byte budget")
        text = document_text(raw, source)
        if guarded:
            text = gateway.inspect(text, "document").text
            if not text or gateway.inspect(source, "document").text != source:
                continue
        for position, part in enumerate(chunk_text(text), 1):
            chunks.append(Chunk(source, f"{source}#{position}", part))
        if len(chunks) > 4096:
            raise ValueError("Corpus too large")
    if not chunks:
        raise NoDocumentsError("No eligible documents in data/docs.")
    return chunks


def save_index(corpus: CorpusIndex, path: Path) -> None:
    """Replace the vectors and their metadata together as one snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with ZipFile(temporary, "w") as archive:
            vectors = corpus.index.reconstruct_n(0, corpus.index.ntotal)
            archive.writestr("vectors.f32", vectors.astype("<f4").tobytes())
            archive.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "tenant": corpus.tenant,
                        "policy": corpus.policy,
                        "sources": {name: source.model_dump() for name, source in corpus.provenance.items()},
                    }
                ),
            )
            archive.writestr(
                "chunks.json", json.dumps([asdict(chunk) for chunk in corpus.chunks], ensure_ascii=False)
            )
            if sum(entry.file_size for entry in archive.infolist()) > 64_000_000:
                raise ValueError("Oversize index")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_index(
    path: Path, *, tenant: str = "default", gateway: Gateway | None = None, guarded: bool = True
) -> CorpusIndex:
    """Validate metadata and rebuild a flat index from bounded raw float arrays."""
    gateway = gateway or Gateway()
    if path.stat().st_size > 65_000_000:
        raise ValueError("Oversize snapshot")
    with ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 64_000_000:
            raise ValueError("Oversize index")
        manifest = json.loads(archive.read("manifest.json"))
        expected = policy_id(gateway) if guarded else "baseline"
        if manifest["tenant"] != tenant or manifest["policy"] != expected:
            raise PermissionError("Index scope changed")
        docs = path.parent / "docs"
        provenance = sources(docs, tenant, gateway.policy.require_manifest)
        if manifest["sources"] != {key: item.model_dump() for key, item in provenance.items()}:
            raise ValueError("Sources changed")
        expected_chunks = _verified_chunks(docs, provenance, gateway, guarded)
        chunks = tuple(Chunk(**item) for item in json.loads(archive.read("chunks.json")))
        if chunks != tuple(expected_chunks):
            raise ValueError("Invalid chunk source")
        vectors = np.frombuffer(archive.read("vectors.f32"), dtype="<f4").reshape(len(chunks), -1)
    if not 0 < vectors.shape[1] <= 4096 or not np.isfinite(vectors).all():
        raise ValueError("Invalid vectors")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return CorpusIndex(index, chunks, tenant, provenance, expected)
