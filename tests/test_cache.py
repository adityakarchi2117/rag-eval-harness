from pathlib import Path

import numpy as np
import pytest

from app.cache import SemanticCache
from app.retrieve import Citation
from eval.cache_eval import is_false_hit


@pytest.mark.parametrize(("threshold", "expected_hit"), [(0.59, True), (0.60, True), (0.61, False)])
def test_cosine_hit_is_inclusive_and_survives_reopen(
    tmp_path: Path, threshold: float, expected_hit: bool
) -> None:
    path = tmp_path / "cache.json"
    first = SemanticCache(path, threshold)
    citation = Citation("policy.md", "policy.md#1", "Leave is 20 days.", 1.0)
    first.store("scope", "Original question", np.array([2.0, 0.0], dtype=np.float32), "20 days", [citation])

    cache = SemanticCache(path, threshold)
    match = cache.lookup("scope", np.array([3.0, 4.0], dtype=np.float32))
    if expected_hit:
        assert match is not None
        assert match.question == "Original question"
        assert match.reply.answer == "20 days"
        assert match.reply.citations == [citation]
        assert match.similarity == pytest.approx(0.6)
    else:
        assert match is None


def test_cache_chooses_closest_match_in_the_same_scope(tmp_path: Path) -> None:
    cache = SemanticCache(tmp_path / "cache.json", 0.5)
    query = np.array([1.0, 0.0], dtype=np.float32)
    cache.store("scope", "Weaker", np.array([3.0, 4.0], dtype=np.float32), "Weaker answer", [])
    cache.store("other", "Exact", query, "Other scope", [])
    cache.store("scope", "Closer", np.array([4.0, 3.0], dtype=np.float32), "Closer answer", [])

    match = cache.lookup("scope", query)
    assert match is not None
    assert match.question == "Closer"
    assert match.similarity == pytest.approx(0.8)
    assert cache.lookup("missing", query) is None
    assert cache.lookup("scope", np.zeros(2, dtype=np.float32)) is None


@pytest.mark.parametrize(
    ("matched_intent", "expected_false_hit"), [(None, False), ("book-loan", False), ("tool-loan", True)]
)
def test_false_hit_uses_expected_answer_labels(matched_intent: str | None, expected_false_hit: bool) -> None:
    assert is_false_hit("book-loan", matched_intent) is expected_false_hit
