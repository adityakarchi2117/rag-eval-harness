"""Trusted local access manifests bind source paths to tenants and content."""

import os
import re
import subprocess  # nosec B404
import sys
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .gateway import Gateway


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    tenant: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def sources(root: Path, tenant: str, require_manifest: bool = False) -> dict[str, Source]:
    """An optional allowlist becomes mandatory for non-default tenants."""
    manifest = root.parent / "access.json"
    if manifest.is_symlink():
        raise PermissionError("Invalid manifest")
    if manifest.exists():
        if manifest.stat().st_size > 1_000_000:
            raise ValueError("Oversize manifest")
        records = TypeAdapter(dict[str, Source]).validate_json(manifest.read_bytes())
        return {name: record for name, record in records.items() if record.tenant == tenant}
    if tenant != "default" or require_manifest:
        raise PermissionError("Missing tenant manifest")
    records = {}
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
            if len(records) >= 256:
                raise ValueError("Too many sources")
            raw = read(root, path)
            total += len(raw)
            if total > 16_000_000:
                raise ValueError("Corpus exceeds byte budget")
            records[path.relative_to(root).as_posix()] = Source(tenant=tenant, sha256=sha256(raw).hexdigest())
    return dict(sorted(records.items()))


def read(root: Path, path: Path) -> bytes:
    if root.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe source path")
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Source exceeds byte limit")
    with path.open("rb") as stream:
        raw = stream.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Source exceeds byte limit")
    return raw


def verified_bytes(root: Path, name: str, record: Source) -> bytes:
    if not re.fullmatch(r"[\w ./-]{1,200}", name) or ".." in name or Path(name).is_absolute():
        raise ValueError("Unsafe source name")
    path = root / name
    if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
        raise ValueError("Unsupported document")
    raw = read(root, path)
    if sha256(raw).hexdigest() != record.sha256:
        raise ValueError("Document changed")
    return raw


def document_text(raw: bytes, name: str) -> str:
    if name.lower().endswith(".pdf"):
        if len(raw) > 2_000_000:
            raise ValueError("Oversize PDF")
        try:
            # Fixed executable and parser script. Only stdin carries document data.
            result = subprocess.run(  # nosec B603
                [sys.executable, "-I", str(Path(__file__).with_name("pdf_worker.py"))],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=10,
                env={
                    k: os.environ[k]
                    for k in ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PROGRAMDATA", "TEMP", "TMP")
                    if k in os.environ
                },
            )
        except subprocess.SubprocessError as error:
            raise ValueError("PDF extraction failed") from error
        return result.stdout.decode("utf8")
    if b"\x00" in raw:
        raise ValueError("Binary input")
    return raw.decode("utf-8-sig")


def policy_id(gateway: Gateway) -> str:
    return sha256(gateway.policy.model_dump_json().encode()).hexdigest()
