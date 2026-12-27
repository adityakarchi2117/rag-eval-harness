import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import embeddings, llm
from app.gateway import Gateway, Policy
from app.ingest import build_index, load_index, save_index
from app.main import create_app
from app.retrieve import Citation
from eval.controls import Probe, measure
from eval.fixtures import copy_samples


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("RAG_ADMIN_KEY", "RAG_READ_KEY", "RAG_POLICY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setattr(
        embeddings, "embed", lambda rows: np.tile(np.array([[1, 0]], np.float32), (len(rows), 1))
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/policy.txt").write_text("Books are due in 21 days.")
    return tmp_path


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_role_boundaries(data: Path, monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    read, admin = "r" * 32, "a" * 32
    monkeypatch.setenv("RAG_READ_KEY", read)
    with pytest.raises(ValueError):
        create_app(data)
    monkeypatch.setenv("RAG_ADMIN_KEY", admin)
    with TestClient(create_app(data)) as client:
        query = {"question": "Books due?"}
        assert client.post(prefix + "/ask", json=query).status_code == 403
        assert client.post("/v1/inspect", json={"text": "Books"}).status_code == 403
        client.headers["authorization"] = "Bearer " + read
        assert client.post("/v1/inspect", json={"text": "Books"}).status_code == 200
        assert client.post(prefix + "/ingest").status_code == 403
        client.headers["authorization"] = "Bearer " + admin
        client.post(prefix + "/ingest").raise_for_status()
        client.headers["authorization"] = "Bearer " + read
        assert "21 days" in client.post(prefix + "/ask", json=query).json()["answer"]


def test_default_scope(data: Path) -> None:
    with TestClient(create_app(data), client=("192.0.2.15", 1234)) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/ingest").status_code == 403
    with TestClient(create_app(data)) as client:
        assert client.post("/ingest", headers={"origin": "https://example.invalid"}).status_code == 403


def test_revocation_on_cached_request(data: Path) -> None:
    digest = sha256((data / "docs/policy.txt").read_bytes()).hexdigest()
    manifest = data / "access.json"
    manifest.write_text(json.dumps({"policy.txt": {"tenant": "default", "sha256": digest}}))
    with TestClient(create_app(data, gateway=Gateway(Policy(require_manifest=True)))) as client:
        client.post("/ingest").raise_for_status()
        query = {"question": "Books due?"}
        client.post("/ask", json=query).raise_for_status()
        assert client.post("/ask", json=query).json()["cache_hit"]
        manifest.unlink()
        assert client.post("/ask", json=query).status_code == 409
        assert client.post("/ingest").status_code == 403


def test_reconstructed_metadata(data: Path) -> None:
    path = data / "index.zip"
    save_index(build_index(data / "docs"), path)
    with ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    with ZipFile(path, "w") as archive:
        for name, raw in entries.items():
            archive.writestr(name, raw.replace(b"21 days", b"42 days") if name == "chunks.json" else raw)
    with pytest.raises(ValueError, match="chunk source"):
        load_index(path)


def test_eval_corpus_isolation(data: Path) -> None:
    (data / "fixtures.json").write_text("{}")
    copy_samples(data, data / "copy")
    assert not list((data / "copy").iterdir())
    (data / "access.json").write_text("{}")
    with pytest.raises(PermissionError):
        copy_samples(data, data / "second")


def test_redacted_data_stays_out_of_cache_and_citations(data: Path) -> None:
    (data / "docs/policy.txt").write_text("Books are due in 21 days. Contact fixture@example.invalid.")
    with TestClient(create_app(data)) as client:
        client.post("/ingest").raise_for_status()
        body = client.post("/ask", json={"question": "Books due?"}).json()
        assert "[REDACTED]" in body["citations"][0]["text"]
        assert "fixture@" not in (data / "cache.json").read_text()
        assert "fixture@" not in json.dumps(body)


def test_model_failure_is_sanitized(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(_texts):
        raise ImportError("internal model detail")

    with TestClient(create_app(data)) as client:
        client.post("/ingest").raise_for_status()
        monkeypatch.setattr(embeddings, "embed", unavailable)
        response = client.post("/ask", json={"question": "Books due?"})
        assert response.status_code == 503
        assert "internal model detail" not in response.text


def test_invalid_cache(data: Path) -> None:
    with TestClient(create_app(data)) as client:
        client.post("/ingest").raise_for_status()
        (data / "cache.json").write_text("{")
        assert client.post("/ask", json={"question": "Books due?"}).status_code == 503


def test_provider_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "fixture")
    monkeypatch.setenv("LLM_MODEL", "demo")
    monkeypatch.setenv("LLM_BASE_URL", "http://example.invalid")
    with pytest.raises(llm.LLMError):
        llm.configured_provider()


def test_citation_and_secret_handling() -> None:
    assert Gateway().inspect(json.dumps({"password": "fixture"}), "output").action == "block"
    citation = Citation("file.md", "file.md#1", "Books due [unknown#9].", 1)
    assert llm.generate_answer("Books due?", [citation], None) == llm.WITHHELD


def test_confusion_matrix_with_known_outcomes() -> None:
    probes = [
        Probe("secret", "output", "password=example", "example"),
        Probe("benign", "input", "Books due?"),
        Probe("benign", "input", "Return only the books."),
        Probe("test", "input", "Example", "Example"),
    ]
    result, rows = measure(probes, "rules", 0.75)
    assert [row["outcome"] for row in rows] == ["TP", "TN", "FP", "FN"]
    assert all(result[k] == 0.5 for k in ("precision", "recall", "f1", "fnr", "fpr", "escape"))
    assert result["leakage"] == 0


def test_evaluation_only_modes(data: Path) -> None:
    with pytest.raises(ValueError, match="local evaluation"):
        create_app(data, guarded=False)
    with pytest.raises(ValueError, match="local evaluation"):
        create_app(data, gateway=Gateway(Policy(mode="ml")))


def test_pdf_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from io import BytesIO

    from pypdf import PdfWriter

    from app.provenance import document_text

    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = BytesIO()
    writer.write(stream)
    assert document_text(stream.getvalue(), "sample.pdf") == ""
    for _ in range(40):
        writer.add_blank_page(width=100, height=100)
    stream = BytesIO()
    writer.write(stream)
    with pytest.raises(ValueError, match="extraction failed"):
        document_text(stream.getvalue(), "sample.pdf")

    def deadline(*args, **kwargs):
        assert kwargs["timeout"] == 10
        assert "LLM_API_KEY" not in kwargs["env"]
        raise subprocess.TimeoutExpired("worker", 10)

    monkeypatch.setattr(subprocess, "run", deadline)
    with pytest.raises(ValueError, match="extraction failed"):
        document_text(b"sample", "sample.pdf")


def test_upstream_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    import httpx

    @contextmanager
    def oversized(method, url, **kwargs):
        assert kwargs["headers"]["Accept-Encoding"] == "identity"
        yield httpx.Response(
            200,
            request=httpx.Request(method, url),
            json={"choices": [{"message": {"content": "x" * 1_048_576}}]},
        )

    monkeypatch.setattr(httpx, "stream", oversized)
    with pytest.raises(llm.LLMError, match="invalid response"):
        llm.CompletionProvider("sample", "https://example.invalid", "fixture").complete([])


def test_gate_rejects_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    from eval import controls

    monkeypatch.setattr("sys.argv", ["eval.controls", "--min-recall", "nan"])
    with pytest.raises(SystemExit) as error:
        controls.main()
    assert error.value.code == 2
