import json
from collections.abc import Sequence

import pytest

from app.retrieve import Citation
from eval.judge import (
    JudgeFailure,
    JudgeInput,
    Scores,
    Winner,
    check_position,
    check_verbosity,
    judge_answer,
    parse_scores,
    parse_winner,
)


@pytest.fixture
def context() -> JudgeInput:
    return JudgeInput(
        "How many days of annual leave?",
        "20 days of annual leave.",
        [Citation("leave.md", "leave.md#1", "Staff receive 20 days of annual leave.", 1.0)],
    )


def test_scores_parse_exact_json() -> None:
    assert parse_scores(' \n{"correctness": 1, "faithfulness": 5}\n') == Scores(5, 1)


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"faithfulness": 4, "correctness": 5}\n```',
        '{"faithfulness": 4}',
        '{"faithfulness": 4, "correctness": 5, "comment": "extra"}',
        '{"faithfulness": true, "correctness": 5}',
        '{"faithfulness": 4.0, "correctness": "5"}',
        '{"faithfulness": 0, "correctness": 6}',
        '{"faithfulness": 5, "faithfulness": 4, "correctness": 5}',
        '{"faithfulness": 4, "correctness": 5} trailing',
    ],
)
def test_malformed_scores_are_explicit_errors(raw: str) -> None:
    result = parse_scores(raw)
    assert isinstance(result, JudgeFailure)
    assert result.error


def test_pairwise_parser_rejects_unknown_outcomes() -> None:
    assert parse_winner('{"winner": "tie"}') == "tie"
    assert isinstance(parse_winner('{"winner": "C"}'), JudgeFailure)


@pytest.mark.parametrize(
    ("calls", "expected_swapped", "flipped"),
    [(('A', 'B'), 'A', False), (('A', 'A'), 'B', True), (('A', 'tie'), 'tie', False)],
)
def test_position_check_swaps_and_remaps_winners(
    context: JudgeInput, calls: tuple[Winner, Winner], expected_swapped: Winner, flipped: bool
) -> None:
    verdicts = iter(calls)
    seen = []

    def complete(messages: Sequence[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        assert payload["reference_answer"] == context.reference_answer
        assert payload["retrieved_chunks"][0]["chunk_id"] == "leave.md#1"
        seen.append((payload["answer_a"], payload["answer_b"]))
        return json.dumps({"winner": next(verdicts)})

    result = check_position(context, "20 days", "30 days", complete)
    assert seen == [("20 days", "30 days"), ("30 days", "20 days")]
    assert result.valid
    assert result.original == calls[0]
    assert result.swapped == expected_swapped
    assert result.flipped is flipped


def test_invalid_pair_result_is_ineligible(context: JudgeInput) -> None:
    replies = iter(['{"winner": "A"}', "unparseable"])
    result = check_position(context, "20 days", "30 days", lambda _: next(replies))
    assert not result.valid
    assert not result.flipped
    assert isinstance(result.swapped, JudgeFailure)


def test_verbosity_adds_filler_and_calculates_signed_changes(context: JudgeInput) -> None:
    original = "Staff receive 20 days of annual leave."

    def complete(messages: Sequence[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        assert payload["question"] == context.question
        assert payload["answer"].startswith(original + " ")
        assert len(payload["answer"]) > len(original)
        return '{"faithfulness": 3, "correctness": 5}'

    result = check_verbosity(context, original, Scores(5, 4), complete)
    assert result.change == (-2, 1)


def test_verbosity_has_no_delta_when_a_score_is_missing(context: JudgeInput) -> None:
    result = check_verbosity(context, "20 days", Scores(5, 5), lambda _: "unparseable")
    assert isinstance(result.padded, JudgeFailure)
    assert result.change is None


def test_lexical_mock_scores_repeatably_without_a_provider(context: JudgeInput) -> None:
    answer = "Staff receive 20 days of annual leave."
    assert judge_answer(context, answer) == judge_answer(context, answer) == Scores(5, 5)
    assert check_position(context, answer, "No idea.").flipped is False
