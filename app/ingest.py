import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import faiss
import numpy as np
from pypdf import PdfReader

from . import embeddings


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: str
    text: str


@dataclass(frozen=True)
class CorpusIndex:
    index: faiss.Index
    chunks: tuple[Chunk, ...]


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


def _read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n\n".join(page.extract_text() for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8-sig")


def build_index(docs_dir: Path) -> CorpusIndex:
    """Assign stable source-relative IDs so citations can be traced to a document."""
    chunks = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        source = path.relative_to(docs_dir).as_posix()
        for position, text in enumerate(chunk_text(_read_document(path)), start=1):
            chunks.append(Chunk(source, f"{source}#{position}", text))

    if not chunks:
        raise NoDocumentsError("No text found in .txt, .md, or .pdf files in data/docs.")

    vectors = embeddings.embed([chunk.text for chunk in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return CorpusIndex(index, tuple(chunks))


def save_index(corpus: CorpusIndex, path: Path) -> None:
    """Replace the vectors and their metadata together as one snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with ZipFile(temporary, "w") as archive:
            archive.writestr("index.faiss", faiss.serialize_index(corpus.index).tobytes())
            archive.writestr("chunks.json", json.dumps([asdict(chunk) for chunk in corpus.chunks]))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_index(path: Path) -> CorpusIndex:
    """Load the paired vectors and chunk rows from a locally built snapshot."""
    with ZipFile(path) as archive:
        vectors = archive.read("index.faiss")
        records = json.loads(archive.read("chunks.json"))
    index = faiss.deserialize_index(np.frombuffer(vectors, dtype=np.uint8))
    chunks = tuple(Chunk(**record) for record in records)
    if index.ntotal != len(chunks):
        raise ValueError("FAISS rows and saved chunk metadata do not match.")
    return CorpusIndex(index, chunks)
