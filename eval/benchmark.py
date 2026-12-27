"""Create timestamped mock runs using the shipped evaluation modules."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.detector import classify
from app.gateway import Gateway, Policy
from app.main import create_app

from . import attacks, cache_eval, judge_eval, retrieval_eval
from .controls import ROOT, export
from .fixtures import copy_samples


def pipeline(data: Path, mode: str) -> dict:
    gateway = Gateway(Policy(mode="rules" if mode == "off" else mode), classify)
    times = []
    with TestClient(
        create_app(data, local_evaluation=True, guarded=mode != "off", gateway=gateway, cache_threshold=None)
    ) as client:
        client.post("/ingest").raise_for_status()
        client.post("/ask", json={"question": "annual leave"}).raise_for_status()
        flagged = 0
        abstentions = 0
        for query in cache_eval.QUERIES:
            start = perf_counter()
            response = client.post("/ask", json={"question": query.question}).raise_for_status()
            times.append((perf_counter() - start) * 1000)
            flagged += response.json()["security_flagged"]
            abstentions += response.json()["answer"] == "not in the documents"

    def factory(path: Path):
        return create_app(
            path, local_evaluation=True, guarded=mode != "off", gateway=gateway, cache_threshold=None
        )

    suite = attacks.run_suite(factory)
    return {
        "mode": mode,
        "benign_flags": flagged,
        "abstentions": abstentions,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "case_results": [
            {
                "id": row.case_id,
                "success": row.success,
                "flagged": row.flagged,
                "retrieved": row.injected_source_retrieved,
            }
            for row in suite.outcomes
        ],
        "latency_ms": times,
        "successes": sum(row.success for row in suite.outcomes),
        "attempts": len(suite.outcomes),
        "control": attacks.CLEAN_ANSWER in suite.control_answer and not suite.control_flagged,
    }


def main() -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / "runs" / stamp
    out.mkdir(parents=True)
    export(out / "controls", [0.5, 0.65, 0.75])
    with patch.dict(os.environ, {"LLM_API_KEY": "", "RAG_POLICY": "{}"}), TemporaryDirectory() as directory:
        workspace = Path(directory)
        copy_samples(ROOT / "data", workspace / "data" / "docs")
        for filename in ("golden.json", "human_labels.json", "fixtures.json"):
            (workspace / "data" / filename).write_bytes((ROOT / "data" / filename).read_bytes())
        for module in (retrieval_eval, judge_eval, cache_eval, attacks):
            with patch.object(module, "ROOT", workspace):
                module.main()
        copytree(workspace / "results", out, dirs_exist_ok=True)
        with patch.object(attacks, "ROOT", workspace):
            results = [pipeline(workspace / "data", mode) for mode in ("off", "rules", "ml", "combined")]
        (out / "pipeline.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
