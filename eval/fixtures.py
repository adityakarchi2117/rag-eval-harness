"""Keep benchmark baselines independent of deployment data and tenant permissions."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ingest import CorpusIndex, build_index
from app.provenance import read


def copy_samples(data: Path, target: Path) -> None:
    if (data / "access.json").exists():
        raise PermissionError("Use an isolated fixture checkout for evaluation.")
    target.mkdir(parents=True)
    for name, digest in json.loads((data / "fixtures.json").read_text()).items():
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Invalid fixture name")
        root = data / "docs"
        raw = read(root, root / name).replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Sample corpus differs from the reviewed fixtures.")
        (target / name).write_bytes(raw)


def sample_index(data: Path) -> CorpusIndex:
    with TemporaryDirectory() as directory:
        docs = Path(directory) / "docs"
        copy_samples(data, docs)
        return build_index(docs)
