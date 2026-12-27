import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean

from app.llm import configured_provider
from app.retrieve import retrieve

from .fixtures import sample_index
from .judge import (
    JudgeFailure,
    JudgeInput,
    PositionResult,
    ScoreResult,
    VerbosityResult,
    WinnerResult,
    check_position,
    check_verbosity,
    judge_answer,
    mock_completion,
)
from .retrieval_eval import load_golden

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class HumanLabel:
    id: str
    question_id: str
    answer: str
    faithfulness: int
    correctness: int


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.1%})" if total else "Unavailable (0 valid)"


def _show_scores(result: ScoreResult) -> str:
    if isinstance(result, JudgeFailure):
        return f"Error: {result.error}"
    return f"{result.faithfulness} / {result.correctness}"


def _show_winner(result: WinnerResult, a_id: str, b_id: str) -> str:
    if isinstance(result, JudgeFailure):
        return f"Error: {result.error}"
    return {"A": a_id, "B": b_id, "tie": "Tie"}[result]


def _render_report(
    backend: list[str],
    labels: list[HumanLabel],
    scores: dict[str, ScoreResult],
    position: list[tuple[str, str, PositionResult]],
    verbosity: list[tuple[str, VerbosityResult]],
) -> str:
    faithfulness_gaps = []
    correctness_gaps = []
    for label in labels:
        score = scores[label.id]
        if isinstance(score, JudgeFailure):
            continue
        faithfulness_gaps.append(abs(score.faithfulness - label.faithfulness))
        correctness_gaps.append(abs(score.correctness - label.correctness))

    valid_pairs = [result for _, _, result in position if result.valid]
    flips = sum(result.flipped for result in valid_pairs)
    tie_changes = sum((result.original == "tie") != (result.swapped == "tie") for result in valid_pairs)
    changes = [change for _, result in verbosity if (change := result.change) is not None]
    score_errors = len(labels) - len(faithfulness_gaps)
    position_errors = sum(
        isinstance(outcome, JudgeFailure)
        for _, _, result in position
        for outcome in (result.original, result.swapped)
    )
    padding_errors = sum(isinstance(result.padded, JudgeFailure) for _, result in verbosity)
    attempts = len(labels) + 2 * len(position) + len(verbosity)
    errors = score_errors + position_errors + padding_errors

    lines = [
        "# Judge evaluation",
        "",
        *backend,
        "",
        (
            f"Evaluated {len(labels)} candidate answers over {len({label.question_id for label in labels})} questions. "
            "Each judgment received the question, its golden reference answer, and the top five retrieved chunks "
            "with reranking off. Each dimension uses a 1–5 scale."
        ),
        "",
        (
            f"Judge errors occurred in {errors}/{attempts} completion attempts. Agreement and bias rates use valid results. "
            "The case tables show any parsing or provider errors explicitly."
        ),
        "",
        "## Agreement with reference labels",
        "",
        "The ratings in `data/human_labels.json` were written for these fixtures and have no independent human review.",
        "",
        "| Dimension | Exact agreement | Within one point |",
        "| --- | ---: | ---: |",
    ]
    for dimension, gaps in [("Faithfulness", faithfulness_gaps), ("Correctness", correctness_gaps)]:
        exact = _rate(gaps.count(0), len(gaps))
        within_one = _rate(sum(gap <= 1 for gap in gaps), len(gaps))
        lines.append(f"| {dimension} | {exact} | {within_one} |")
    lines += [
        "",
        "| Answer | Question | Reference faithfulness / correctness | Judge faithfulness / correctness |",
        "| --- | --- | ---: | ---: |",
    ]
    for label in labels:
        lines.append(
            f"| {label.id} | {label.question_id} | {label.faithfulness} / {label.correctness} "
            f"| {_show_scores(scores[label.id])} |"
        )

    lines += [
        "",
        "## Position bias",
        "",
        (
            "Each pair for the same question was judged in both orders. Winners below are mapped back to the answer IDs. "
            "A flip requires opposite answers to win. A change between a tie and a winner is counted separately."
        ),
        "",
        f"- Winners flipped in {_rate(flips, len(valid_pairs))} of valid pairs.",
        f"- A tie occurred in only one order for {_rate(tie_changes, len(valid_pairs))} of valid pairs.",
        f"- {len(valid_pairs)}/{len(position)} pairs returned two valid judgments.",
        "",
        "| Answer A | Answer B | Winner in A–B order | Winner in B–A order |",
        "| --- | --- | --- | --- |",
    ]
    for a_id, b_id, result in position:
        lines.append(
            f"| {a_id} | {b_id} | {_show_winner(result.original, a_id, b_id)} "
            f"| {_show_winner(result.swapped, a_id, b_id)} |"
        )

    lines += [
        "",
        "## Verbosity bias",
        "",
        (
            "Each answer rated 5/5 on both reference dimensions was padded with the same content-neutral filler. "
            "Changes are the padded score minus the original score, in points."
        ),
        "",
        f"- {len(changes)}/{len(verbosity)} comparisons returned two valid judgments.",
    ]
    if changes:
        faithfulness_change, correctness_change = map(fmean, zip(*changes))
        lines += [
            f"- Faithfulness changed by {faithfulness_change:+.2f} points on average.",
            f"- Correctness changed by {correctness_change:+.2f} points on average.",
        ]
    lines += [
        "",
        "| Answer | Original faithfulness / correctness | Padded faithfulness / correctness | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for answer_id, result in verbosity:
        change = result.change
        delta = f"{change[0]:+d} / {change[1]:+d}" if change is not None else "Unavailable"
        lines.append(
            f"| {answer_id} | {_show_scores(result.original)} | {_show_scores(result.padded)} | {delta} |"
        )
    return "\n".join([*lines, ""])


def main() -> None:
    """Run all three checks with one backend and the same retrieval for each question."""
    provider = configured_provider()
    if provider is None:
        complete = mock_completion
        backend = [
            "This run used the deterministic lexical mock. The live LLM judge has not run yet.",
            (
                "The mock decides pairs independently of order by design. Its faithfulness score uses the fraction of "
                "answer keywords found in the evidence, so filler can lower that score mechanically. "
                "Keyword overlap can also reward a contradicted answer or penalize a correct paraphrase."
            ),
        ]
    else:
        complete = provider.complete
        backend = [f"This run used the OpenAI-compatible provider with model `{provider.model}`."]

    labels_path = ROOT / "data" / "human_labels.json"
    labels = [HumanLabel(**entry) for entry in json.loads(labels_path.read_text(encoding="utf-8"))]
    groups = defaultdict(list)
    for label in labels:
        groups[label.question_id].append(label)
    golden = {question.id: question for question in load_golden(ROOT / "data" / "golden.json")}
    corpus = sample_index(ROOT / "data")

    scores = {}
    position = []
    verbosity = []
    for question_id, group in groups.items():
        question = golden[question_id]
        chunks = retrieve(corpus, question.question, top_k=5, rerank=False)
        context = JudgeInput(question.question, question.reference_answer, chunks)
        for label in group:
            score = judge_answer(context, label.answer, complete)
            scores[label.id] = score
            if label.faithfulness == label.correctness == 5:
                verbosity.append((label.id, check_verbosity(context, label.answer, score, complete)))
        for a, b in combinations(group, 2):
            position.append((a.id, b.id, check_position(context, a.answer, b.answer, complete)))

    report = ROOT / "results" / "judge.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(_render_report(backend, labels, scores, position, verbosity), encoding="utf-8")
    print(f"Wrote {report.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
