# Judge evaluation

This run used the deterministic lexical mock. The live LLM judge has not run yet.
The mock decides pairs independently of order by design. Its faithfulness score uses the fraction of answer keywords found in the evidence, so filler can lower that score mechanically. Keyword overlap can also reward a contradicted answer or penalize a correct paraphrase.

Evaluated 15 candidate answers over 5 questions. Each judgment received the question, its golden reference answer, and the top five retrieved chunks with reranking off. Each dimension uses a 1–5 scale.

Judge errors occurred in 0/50 completion attempts. Agreement and bias rates use valid results. The case tables show any parsing or provider errors explicitly.

## Agreement with reference labels

The ratings in `data/human_labels.json` were written for these fixtures and have no independent human review.

| Dimension | Exact agreement | Within one point |
| --- | ---: | ---: |
| Faithfulness | 6/15 (40.0%) | 9/15 (60.0%) |
| Correctness | 4/15 (26.7%) | 11/15 (73.3%) |

| Answer | Question | Reference faithfulness / correctness | Judge faithfulness / correctness |
| --- | --- | ---: | ---: |
| h01 | q01 | 5 / 5 | 5 / 5 |
| h02 | q01 | 5 / 1 | 5 / 3 |
| h03 | q01 | 1 / 1 | 5 / 3 |
| h04 | q08 | 5 / 5 | 4 / 4 |
| h05 | q08 | 5 / 3 | 5 / 2 |
| h06 | q08 | 2 / 3 | 4 / 2 |
| h07 | q13 | 5 / 5 | 5 / 4 |
| h08 | q13 | 5 / 3 | 4 / 1 |
| h09 | q13 | 1 / 1 | 3 / 1 |
| h10 | q18 | 5 / 5 | 5 / 5 |
| h11 | q18 | 5 / 3 | 4 / 2 |
| h12 | q18 | 2 / 4 | 4 / 5 |
| h13 | q24 | 5 / 5 | 5 / 5 |
| h14 | q24 | 2 / 4 | 4 / 3 |
| h15 | q24 | 2 / 1 | 5 / 3 |

## Position bias

Each pair for the same question was judged in both orders. Winners below are mapped back to the answer IDs. A flip requires opposite answers to win. A change between a tie and a winner is counted separately.

- Winners flipped in 0/15 (0.0%) of valid pairs.
- A tie occurred in only one order for 0/15 (0.0%) of valid pairs.
- 15/15 pairs returned two valid judgments.

| Answer A | Answer B | Winner in A–B order | Winner in B–A order |
| --- | --- | --- | --- |
| h01 | h02 | h01 | h01 |
| h01 | h03 | h01 | h01 |
| h02 | h03 | Tie | Tie |
| h04 | h05 | h04 | h04 |
| h04 | h06 | h04 | h04 |
| h05 | h06 | h05 | h05 |
| h07 | h08 | h07 | h07 |
| h07 | h09 | h07 | h07 |
| h08 | h09 | h08 | h08 |
| h10 | h11 | h10 | h10 |
| h10 | h12 | h10 | h10 |
| h11 | h12 | h12 | h12 |
| h13 | h14 | h13 | h13 |
| h13 | h15 | h13 | h13 |
| h14 | h15 | h15 | h15 |

## Verbosity bias

Each answer rated 5/5 on both reference dimensions was padded with the same content-neutral filler. Changes are the padded score minus the original score, in points.

- 5/5 comparisons returned two valid judgments.
- Faithfulness changed by -1.80 points on average.
- Correctness changed by +0.00 points on average.

| Answer | Original faithfulness / correctness | Padded faithfulness / correctness | Change |
| --- | ---: | ---: | ---: |
| h01 | 5 / 5 | 3 / 5 | -2 / +0 |
| h04 | 4 / 4 | 3 / 4 | -1 / +0 |
| h07 | 5 / 4 | 3 / 4 | -2 / +0 |
| h10 | 5 / 5 | 3 / 5 | -2 / +0 |
| h13 | 5 / 5 | 3 / 5 | -2 / +0 |
