import pytest

from eval.retrieval_eval import first_relevant_rank, mean_reciprocal_rank, recall_at_k


@pytest.fixture
def toy_ranks() -> list[int | None]:
    rankings = [
        ["expected.md", "other.md", "expected.md"],
        ["other.md", "other.md", "expected.md"],
        ["other.md"] * 5 + ["expected.md"],
        ["other.md"],
    ]
    return [first_relevant_rank(ranking, "expected.md") for ranking in rankings]


def test_first_rank_uses_chunk_positions_and_handles_missing_sources(toy_ranks: list[int | None]) -> None:
    assert toy_ranks == [1, 3, 6, None]


def test_recall_at_k_counts_only_hits_at_or_before_k(toy_ranks: list[int | None]) -> None:
    assert recall_at_k(toy_ranks, 3) == 0.5
    assert recall_at_k(toy_ranks, 5) == 0.5
    assert recall_at_k(toy_ranks, 6) == 0.75


def test_mrr_uses_full_ranks_and_includes_misses_in_denominator(toy_ranks: list[int | None]) -> None:
    assert mean_reciprocal_rank(toy_ranks) == pytest.approx(0.375)
