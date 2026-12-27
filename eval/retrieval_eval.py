import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

from app.embeddings import EMBEDDING_MODEL
from app.ingest import CorpusIndex
from app.retrieve import RERANKER_MODEL, retrieve

from .fixtures import sample_index

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = 5


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    expected_source: str
    reference_answer: str


@dataclass(frozen=True)
class QueryResult:
    golden: GoldenQuestion
    first_source: str
    expected_rank: int | None


def first_relevant_rank(ranking: Sequence[str], expected_source: str) -> int | None:
    """Find the first matching chunk while preserving positions of duplicate sources."""
    return next((rank for rank, source in enumerate(ranking, 1) if source == expected_source), None)


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """With one expected source per query, recall is the fraction found by rank k."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return fmean(rank is not None and rank <= k for rank in ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Reward earlier matches and include unanswered queries as zeroes."""
    return fmean(0.0 if rank is None else 1 / rank for rank in ranks)


def load_golden(path: Path) -> list[GoldenQuestion]:
    """Share the same question and reference data across evaluations."""
    questions = [GoldenQuestion(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
    if not questions:
        raise ValueError("The golden set must contain at least one question.")
    return questions


def evaluate(corpus: CorpusIndex, questions: Sequence[GoldenQuestion], *, rerank: bool) -> list[QueryResult]:
    """Use a full ranking of the small corpus so MRR can include ranks beyond five."""
    results = []
    for question in questions:
        hits = retrieve(corpus, question.question, top_k=len(corpus.chunks), rerank=rerank)
        ranking = [hit.source for hit in hits]
        results.append(
            QueryResult(question, ranking[0], first_relevant_rank(ranking, question.expected_source))
        )
    return results


def _render_report(corpus: CorpusIndex, without: list[QueryResult], with_reranking: list[QueryResult]) -> str:
    document_count = len({chunk.source for chunk in corpus.chunks})
    lines = [
        "# Retrieval evaluation",
        "",
        (
            f"Evaluated {len(without)} labeled questions against {document_count} documents "
            f"({len(corpus.chunks)} chunks)."
        ),
        f"Embeddings used `{EMBEDDING_MODEL}`. Reranking used `{RERANKER_MODEL}`.",
        "",
        (
            "Recall@5 counts whether any chunk from the expected source appears in the first five results. "
            "MRR averages the reciprocal rank of the first matching chunk across the full ranking. "
            "Multiple chunks from the same source occupy separate positions."
        ),
        "",
        "| Reranking | Recall@5 | MRR | Top-5 misses |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, results in [("Off", without), ("On", with_reranking)]:
        ranks = [result.expected_rank for result in results]
        misses = sum(rank is None or rank > CUTOFF for rank in ranks)
        lines.append(
            f"| {label} | {recall_at_k(ranks, CUTOFF):.4f} | {mean_reciprocal_rank(ranks):.4f} | {misses} |"
        )

    if len(corpus.chunks) < 2 * CUTOFF:
        lines += [
            "",
            "The top five cover most of this small index, so Recall@5 has limited room to distinguish runs.",
        ]

    lines += [
        "",
        "## Per-question failures",
        "",
        (
            "Questions appear here when the expected source failed to rank first in either mode. "
            "Ranks above five and missing sources count as top-5 misses."
        ),
    ]
    failures = [
        (off, on)
        for off, on in zip(without, with_reranking, strict=True)
        if off.expected_rank != 1 or on.expected_rank != 1
    ]
    if not failures:
        return "\n".join([*lines, "", "Every expected source ranked first in both modes.", ""])

    lines += [
        "",
        "| ID | Question | Expected source | Off rank | Off first source | On rank | On first source |",
        "| --- | --- | --- | ---: | --- | ---: | --- |",
    ]
    for off, on in failures:
        golden = off.golden
        question = golden.question.replace("|", r"\|")
        lines.append(
            f"| {golden.id} | {question} | `{golden.expected_source}` | "
            f"{off.expected_rank or 'Missing'} | `{off.first_source}` | "
            f"{on.expected_rank or 'Missing'} | `{on.first_source}` |"
        )
    return "\n".join([*lines, ""])


def main() -> None:
    """Build one index from the current documents and record both measured runs."""
    questions = load_golden(ROOT / "data" / "golden.json")
    corpus = sample_index(ROOT / "data")
    unknown_sources = {question.expected_source for question in questions} - {
        chunk.source for chunk in corpus.chunks
    }
    if unknown_sources:
        raise ValueError(f"Expected sources missing from the index: {', '.join(sorted(unknown_sources))}")

    without = evaluate(corpus, questions, rerank=False)
    with_reranking = evaluate(corpus, questions, rerank=True)
    report = ROOT / "results" / "retrieval.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(_render_report(corpus, without, with_reranking), encoding="utf-8")
    report.with_suffix(".json").write_text(
        json.dumps(
            {"off": [asdict(q) for q in without], "on": [asdict(q) for q in with_reranking]}, indent=2
        ),
        encoding="utf8",
    )
    print(f"Wrote {report.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
