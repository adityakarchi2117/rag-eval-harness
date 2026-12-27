import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import llm
from app.cache import SemanticCache
from app.main import create_app

from .fixtures import copy_samples

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.85, 0.90, 0.93, 0.95, 0.97)


@dataclass(frozen=True)
class Query:
    id: str
    intent: str
    question: str


SEEDS = (
    Query("q01", "annual-leave", "How many days of annual leave do employees get per calendar year?"),
    Query("q02", "volunteer-leave", "How many days of volunteer leave do employees get per calendar year?"),
    Query("q03", "lantern-runtime", "How long does the Beacon L4 battery last on low brightness?"),
    Query("q04", "lantern-charge", "How long does the Beacon L4 battery take to charge?"),
    Query(
        "q05",
        "unused-return",
        "What is the deadline to request a return for an unused Beacon store purchase?",
    ),
    Query("q06", "delivery-damage", "What is the deadline to report damage for a Beacon store purchase?"),
    Query(
        "q07", "book-loan", "How many days can I borrow a book from Willow Branch Library before it is due?"
    ),
    Query(
        "q08", "tool-loan", "How many days can I borrow a tool from Willow Branch Library before it is due?"
    ),
    Query("q09", "hotel-cap", "What is the hotel reimbursement cap per night before taxes?"),
    Query("q10", "garden-compost", "Which bin takes fruit and vegetable scraps in the community garden?"),
)
PARAPHRASES = (
    Query("q11", "annual-leave", "How many days of annual vacation do employees receive each year?"),
    Query(
        "q12", "volunteer-leave", "How many paid days off can employees use to volunteer each calendar year?"
    ),
    Query("q13", "lantern-runtime", "How many hours will a charged Beacon L4 last on its dimmest setting?"),
    Query("q14", "lantern-charge", "How long does it take to charge an empty Beacon L4 battery?"),
    Query(
        "q15", "unused-return", "How long after delivery can I return an unused purchase to the Beacon store?"
    ),
    Query("q16", "delivery-damage", "How long do I have to report a damaged Beacon store delivery?"),
    Query("q17", "book-loan", "How many days is a book loan at Willow Branch Library?"),
    Query("q18", "tool-loan", "How many days is a tool loan at Willow Branch Library?"),
    Query("q19", "hotel-cap", "What is the nightly hotel reimbursement limit, excluding taxes?"),
    Query("q20", "garden-compost", "Where should I put vegetable and fruit scraps at the community garden?"),
)
REPEATS = tuple(
    Query(f"q{index:02}", seed.intent, seed.question) for index, seed in enumerate(SEEDS, start=21)
)
QUERIES = SEEDS + PARAPHRASES + REPEATS


@dataclass(frozen=True)
class RequestResult:
    query: Query
    matched_query: Query | None
    similarity: float | None
    latency_ms: float


@dataclass(frozen=True)
class Measurement:
    requests: list[RequestResult]
    generation_calls: int


def is_false_hit(expected_intent: str, matched_intent: str | None) -> bool:
    """A retrieved cache entry counts as false when its answer label differs."""
    return matched_intent is not None and matched_intent != expected_intent


def _measure(data: Path, threshold: float | None) -> Measurement:
    (data / "cache.json").unlink(missing_ok=True)
    requests = []
    seen: dict[str, Query] = {}
    matched_question = None
    generation_calls = 0
    lookup = SemanticCache.lookup
    generate = llm.generate_answer

    def record_lookup(cache, scope, embedding):
        nonlocal matched_question
        match = lookup(cache, scope, embedding)
        matched_question = match.question if match is not None else None
        return match

    def record_generation(*args, **kwargs):
        nonlocal generation_calls
        generation_calls += 1
        return generate(*args, **kwargs)

    with (
        patch.object(SemanticCache, "lookup", record_lookup),
        patch.object(llm, "generate_answer", record_generation),
        TestClient(create_app(data, local_evaluation=True, cache_threshold=threshold)) as client,
    ):
        for query in QUERIES:
            matched_question = None
            start = perf_counter()
            response = client.post("/ask", json={"question": query.question, "top_k": 5, "rerank": False})
            elapsed_ms = (perf_counter() - start) * 1000
            response.raise_for_status()
            result = response.json()
            match = None
            if result["cache_hit"]:
                if matched_question is None or matched_question not in seen:
                    raise RuntimeError("A cache hit must identify a question previously seen in this run.")
                match = seen[matched_question]
            requests.append(RequestResult(query, match, result["similarity"], elapsed_ms))
            seen.setdefault(query.question, query)
    return Measurement(requests, generation_calls)


def _rate(part: int, total: int) -> str:
    return f"{part}/{total} ({part / total:.1%})" if total else "0/0 (no hits)"


def _render_report(baseline: Measurement, runs: list[tuple[float, Measurement]], *, backend: str) -> str:
    baseline_mean = fmean(row.latency_ms for row in baseline.requests)
    lines = [
        "# Semantic cache evaluation",
        "",
        (
            f"Replayed {len(QUERIES)} queries per run with {backend} and real MiniLM embeddings. "
            f"The stream is ordered as {len(SEEDS)} initial questions, {len(PARAPHRASES)} paraphrases, and "
            f"{len(REPEATS)} exact repeats. Initial questions include unrelated topics and near-misses with different answers."
        ),
        "",
        (
            "Each threshold starts with an empty cache and reuses the same FAISS snapshot. "
            "The embedding model was warmed before timing. Latency is wall-clock time around each in-process `/ask` "
            "request, including cache reads and writes. Retrieval uses the API defaults of five chunks and reranking off."
        ),
        "",
        (
            "Hit rate uses all requests. False-hit rate uses cache hits and compares the matched question’s labeled "
            "answer intent with the requested intent. The labels measure cache substitution independently of answer quality."
        ),
        "",
        "| Cache threshold | Hits / requests | False hits / hits | Mean latency (ms) | Generation calls | Calls saved |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Off | {_rate(0, len(baseline.requests))} | {_rate(0, 0)} | "
            f"{baseline_mean:.2f} | {baseline.generation_calls} | 0 |"
        ),
    ]
    failures = []
    for threshold, run in runs:
        hits = [row for row in run.requests if row.matched_query is not None]
        false_hits = []
        for row in hits:
            match = row.matched_query
            if match is not None and is_false_hit(row.query.intent, match.intent):
                false_hits.append(row)
                failures.append((threshold, row, match))
        calls_saved = baseline.generation_calls - run.generation_calls
        lines.append(
            f"| {threshold:.2f} | {_rate(len(hits), len(run.requests))} | {_rate(len(false_hits), len(hits))} | "
            f"{fmean(row.latency_ms for row in run.requests):.2f} | {run.generation_calls} | {calls_saved} |"
        )

    lines += [
        "",
        (
            "Calls saved is the measured difference in answer-generation invocations versus the uncached run. "
            "With a live provider, each avoided invocation for this corpus corresponds to one avoided LLM request."
        ),
    ]
    if backend == "the no-key mock":
        lines += [
            "This run made zero live LLM calls. Latency reflects local retrieval, mock generation, and file I/O.",
        ]
    if all(fmean(row.latency_ms for row in run.requests) > baseline_mean for _, run in runs):
        lines.append("All five cached runs had higher mean latency than the uncached run on this workload.")

    lines += ["", "## False hits", ""]
    if failures:
        lines += [
            "| Threshold | Request | Expected intent | Cached question | Cached intent | Cosine similarity |",
            "| ---: | --- | --- | --- | --- | ---: |",
        ]
        for threshold, row, match in failures:
            lines.append(
                f"| {threshold:.2f} | {row.query.id} | {row.query.intent} | {match.id} | {match.intent} "
                f"| {row.similarity:.4f} |"
            )
    else:
        lines.append("Every cached answer came from a question with the same labeled intent.")
    lines += [
        "",
        "## Query sequence",
        "",
        "| ID | Expected answer intent | Question |",
        "| --- | --- | --- |",
    ]
    for query in QUERIES:
        lines.append(f"| {query.id} | {query.intent} | {query.question} |")
    return "\n".join([*lines, ""])


def main() -> None:
    """Measure one cold-cache run per threshold after warming the model once."""
    provider = llm.configured_provider()
    backend = f"the OpenAI-compatible model `{provider.model}`" if provider else "the no-key mock"
    with TemporaryDirectory(prefix="rag-cache-eval-") as directory:
        data = Path(directory)
        copy_samples(ROOT / "data", data / "docs")
        with TestClient(create_app(data, local_evaluation=True, cache_threshold=None)) as client:
            client.post("/ingest").raise_for_status()
            client.post("/ask", json={"question": QUERIES[0].question}).raise_for_status()
        baseline = _measure(data, None)
        runs = [(threshold, _measure(data, threshold)) for threshold in THRESHOLDS]

    report = ROOT / "results" / "cache.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(_render_report(baseline, runs, backend=backend), encoding="utf-8")
    report.with_suffix(".json").write_text(
        json.dumps([{"threshold": t, **asdict(m)} for t, m in [(None, baseline), *runs]], indent=2),
        encoding="utf8",
    )
    print(f"Wrote {report.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
