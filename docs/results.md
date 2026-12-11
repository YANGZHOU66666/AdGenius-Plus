# Results: SFT vs OPD test evaluation (v1)

**English** | [简体中文](results.zh-CN.md)

This document reports the final evaluation of the 0.8B student trained with SFT and with OPD on 1,000 test products: ad quality (pairwise + Bradley–Terry) and factual accuracy (rubric). Training is described in [Training](training.md), and the evaluation method in [Evaluation](evaluation.md). Status as of **2026-11-24**.

## 1. Conclusions

The two evaluations point in opposite directions: **the judge prefers the ads written by SFT (significantly at 2k and 8k), and the ads written by OPD conflict less with the product information (significantly at 1k and 2k).**

| Scale | Ad quality: OPD win rate vs SFT [95% interval] | Factual accuracy: conflict rate difference OPD − SFT [95% interval] |
|---|---|---|
| 1k | 0.486 [0.46, 0.51]: no evidence of a difference | −3.7 points [−5.9, −1.5]: OPD fewer |
| 2k | 0.467 [0.44, 0.49]: SFT better | −3.0 [−5.2, −0.8]: OPD fewer |
| 4k | 0.493 [0.47, 0.52]: no evidence of a difference | −1.7 [−3.7, +0.3]: no evidence of a difference |
| 8k | 0.446 [0.42, 0.47]: SFT better | −1.9 [−3.8, 0.0]: borderline; the upper end of the interval is exactly 0 |

- **Ad quality:** With a single seed, OPD does not beat SFT at any scale, and SFT is significantly better at 2k and 8k. The plan's hypothesis that "OPD is more data-efficient when there are few products" is not supported: at 1k there is no evidence of a difference between the two.
- **Factual accuracy:** With a single seed, OPD's point estimate of the conflict rate is lower than SFT's at all four scales. The gap is significant at 1k and 2k and borderline at 8k; at 4k there is no evidence of a difference.
- **Training itself has a clear effect:** After training on 1k products, both methods win about 0.87–0.88 of pairs against the untrained student, and the conflict rate drops from 17.9% to 7.7%–11.4%. More data helps, but not at every step and not on every measure. On ad quality, both methods improve significantly from 1k to 2k and from 4k to 8k, while at 2k→4k the win-rate intervals of both include 0.5. On conflict rate, SFT falls significantly from 1k to 8k (by 3.4 points), but OPD's 1k-to-8k change is not significant (+1.6 [−0.4, +3.6]), and no step between neighboring scales is significant for either method. The 397B teacher is still ahead: it wins 0.67 against SFT 8k and has a conflict rate of 2.8%.

The decision rule was fixed in advance, with one later addition described below ([Evaluation](evaluation.md) Section 9): a conclusion is drawn only when the interval excludes "no difference" (win rate 0.5, conflict rate difference 0). Both methods were trained with only 1 seed, so the intervals reflect only the variation from sampling products, not the variation from retraining. The win rate differences of 3 to 5 points at 2k and 8k, and the conflict rate differences of 2 to 4 points, could all come from training randomness.

One part of the rule was added after the test results were seen: the "borderline" label for an interval end that is exactly 0. It was added in the same commit (`7385c26`) that switched the conflict-rate intervals to exact computation, which moved the upper end of the 8k interval from −0.1 to exactly 0. The rule fixed in advance (commit `e1c2057`) says only that the interval must exclude "no difference"; under that rule the 8k conflict-rate difference reads "no evidence of a difference".

## 2. Evaluation setup

**Systems (10)**: each system generates 1 ad for each of the 1,000 test products, all as GenerationResult v1.1.

| System | Description | Truncated | Failed |
|---|---|---:|---:|
| `base` | Qwen3.5-0.8B before training | 21 | 0 |
| `sft_1k` … `sft_8k` | SFT (learning rate 5e-6) checkpoints at 1k/2k/4k/8k products | 0 | 0 |
| `opd_1k` … `opd_8k` | OPD (`beta=0.5`, learning rate 2e-6) checkpoints at 1k/2k/4k/8k | 1 each at 1k and 2k; 0 at 4k and 8k | 0 |
| `teacher_397b` | Qwen3.5-397B teacher | 0 | 0 |

Truncated ads keep their original text and are evaluated as usual. In pairwise, a generation failure counts as a loss; rubric skips items with no ad to judge. There were no failures in this run.

**Judge**: both evaluations use DeepSeek (`deepseek-flash`). It had the highest agreement of all judges in both the pairwise and the rubric calibration; the reasons for the choice are in [Evaluation](evaluation.md) Section 5 and the [four-judge comparison](../results/pairwise/comparison/report.md). DeepSeek is not from the same model family as the student or the teacher.

**Design before results**: the comparison design ([test_sft_opd_v1.toml](../configs/eval/bt/test_sft_opd_v1.toml)) was committed (`e1c2057`) before any test judgment. The design and the judge configuration were not changed after that. Two things were changed after the results were seen: the conflict-rate intervals were switched to exact computation (Section 4.1), and the "borderline" label was added to the decision rule (Section 1). Together they moved the 8k conflict-rate difference from significant to borderline.

## 3. Ad quality: pairwise + Bradley–Terry

### 3.1 Method

- **Protocol**: `pairwise-v0.2`. The judge sees only the text of the two ads, not the product information, and decides which one would perform better in a feed. Each pair is judged once in AB order and once in BA order.
- **Comparison design**: 16 comparisons of 1,000 products each, 16,000 pairs and 32,000 judge calls in total. The comparisons are:

  | Category | Comparison | Count |
  |---|---|---:|
  | Main result | OPD vs SFT, 1k / 2k / 4k / 8k | 4 |
  | Scale chain | SFT 1k–2k, 2k–4k, 4k–8k; the same three for OPD | 6 |
  | Starting point | `base` vs SFT 1k, OPD 1k, SFT 8k, OPD 8k | 4 |
  | Reference | teacher vs SFT 8k, teacher vs OPD 8k | 2 |

- **Scoring**: the two orders of each pair are averaged. Winning both counts as 1, opposite results count as 0.5 (a tie), and losing both counts as 0.
- **Bradley–Terry fit**: `base` is fixed at 0, and a score difference of 1 corresponds to an expected win rate of 73%. Each comparison gets 0.5 virtual ties; product-level bootstrap with 2,000 resamples. Method in [Evaluation](evaluation.md) Section 7.

**Judge run**: all 32,000 calls succeeded, with no failures or retries. The two orders agreed on 73.7% of pairs; the other 26.3% are order-inconsistent and score 0.5. These systems are close in quality, so many such pairs are expected. The first-position choice rate is 49.5%, so the judge does not favor the ad it sees first.

### 3.2 Bradley–Terry scores

| System | Score | 95% interval |
|---|---:|---|
| `teacher_397b` | 3.53 | [3.38, 3.70] |
| `sft_8k` | 2.80 | [2.66, 2.96] |
| `opd_8k` | 2.61 | [2.47, 2.77] |
| `sft_4k` | 2.53 | [2.39, 2.67] |
| `sft_2k` | 2.46 | [2.33, 2.62] |
| `opd_4k` | 2.46 | [2.32, 2.61] |
| `opd_2k` | 2.35 | [2.22, 2.49] |
| `sft_1k` | 1.99 | [1.86, 2.14] |
| `opd_1k` | 1.94 | [1.80, 2.08] |
| `base` | 0 | — |

**Fit check**: the BT-predicted win rates of all 16 comparisons fall inside the observed intervals (cycle rank 7). "One score per system" summarizes these comparisons well.

### 3.3 Individual comparisons

Win rates are for the first system in each row.

| Comparison | Win / tie / loss | Win rate [95% interval] | BT prediction |
|---|---|---|---:|
| OPD 1k vs SFT 1k | 355 / 263 / 382 | 0.486 [0.46, 0.51] | 0.486 |
| OPD 2k vs SFT 2k | 308 / 318 / 374 | 0.467 [0.44, 0.49] | 0.471 |
| OPD 4k vs SFT 4k | 320 / 347 / 333 | 0.493 [0.47, 0.52] | 0.484 |
| OPD 8k vs SFT 8k | 281 / 329 / 390 | 0.446 [0.42, 0.47] | 0.452 |
| SFT 2k vs 1k | 459 / 310 / 231 | 0.614 [0.59, 0.64] | 0.616 |
| SFT 4k vs 2k | 346 / 344 / 310 | 0.518 [0.49, 0.54] | 0.515 |
| SFT 8k vs 4k | 390 / 343 / 267 | 0.561 [0.54, 0.58] | 0.569 |
| OPD 2k vs 1k | 444 / 311 / 245 | 0.600 [0.57, 0.62] | 0.602 |
| OPD 4k vs 2k | 344 / 356 / 300 | 0.522 [0.496, 0.547] | 0.528 |
| OPD 8k vs 4k | 363 / 355 / 282 | 0.540 [0.52, 0.56] | 0.537 |
| SFT 1k vs `base` | 820 / 119 / 61 | 0.879 [0.86, 0.90] | 0.880 |
| OPD 1k vs `base` | 804 / 134 / 62 | 0.871 [0.85, 0.89] | 0.874 |
| SFT 8k vs `base` | 907 / 71 / 22 | 0.943 [0.93, 0.95] | 0.943 |
| OPD 8k vs `base` | 898 / 76 / 26 | 0.936 [0.92, 0.95] | 0.931 |
| Teacher vs SFT 8k | 529 / 289 / 182 | 0.673 [0.65, 0.70] | 0.674 |
| Teacher vs OPD 8k | 591 / 251 / 158 | 0.717 [0.69, 0.74] | 0.715 |

**Scale**: overall, both methods improve with more data. The largest gain is from 1k to 2k, where the win rate between the two steps is about 0.60. Later gains are smaller but do not shrink at every step: at 2k→4k the intervals of both methods include 0.5 (SFT 0.518, OPD 0.522), while at 4k→8k both methods improve significantly (SFT 0.561, OPD 0.540).

## 4. Factual accuracy: rubric

### 4.1 Method

- **Protocol**: `factual_support` from `rubric-v0.2` (rules in [rubric v0.2](rubric.md)). The judge sees the same product information that was used at generation time and one ad, and decides whether the ad conflicts with the information. When it judges a conflict, it must quote the text on both sides.
- **Scale**: the 10,000 ads of the 10 systems were judged in a single run, with the same judge and the same set of products. All 10,000 calls succeeded on the first attempt.
- **Intervals**: conflict rates and pairwise differences use a product-level bootstrap. Each system has only one ad per product and each result is either 0 or 1, so the bootstrap distribution can be computed exactly, without resampling (`rubric_metrics.py`, recorded as `"method": "exact"` in `metrics.json`). An earlier version used 10,000 resamples; because of sampling error it gave [−3.8, −0.1] for the 8k difference, while the exact value is [−3.8, 0.0].

### 4.2 Conflict rate by system

| System | Judged as conflict | Conflict rate [95% interval] |
|---|---:|---|
| `base` | 179 | 17.9% [15.6, 20.3] |
| `sft_1k` | 114 | 11.4% [9.5, 13.4] |
| `sft_2k` | 109 | 10.9% [9.0, 12.9] |
| `sft_4k` | 92 | 9.2% [7.4, 11.0] |
| `sft_8k` | 80 | 8.0% [6.4, 9.7] |
| `opd_1k` | 77 | 7.7% [6.1, 9.4] |
| `opd_2k` | 79 | 7.9% [6.3, 9.6] |
| `opd_4k` | 75 | 7.5% [5.9, 9.2] |
| `opd_8k` | 61 | 6.1% [4.7, 7.6] |
| `teacher_397b` | 28 | 2.8% [1.8, 3.9] |

In total, 14 ads were judged as conflicts without quoting the product information. Under the rules these should not count as conflicts, but the table above still counts them. They are spread across the systems, 0 to 5 per system. If they are counted as no conflict instead, the 1k and 2k differences remain significant, and the 8k difference becomes −1.7 [−3.6, +0.2], an interval that crosses 0 (in the official statistics the upper end is exactly 0, which is borderline).

### 4.3 Key differences

Paired differences on the same products (first minus second), in points:

| Comparison | Conflict rate difference [95% interval] |
|---|---|
| OPD 1k − SFT 1k | −3.7 [−5.9, −1.5] |
| OPD 2k − SFT 2k | −3.0 [−5.2, −0.8] |
| OPD 4k − SFT 4k | −1.7 [−3.7, +0.3] |
| OPD 8k − SFT 8k | −1.9 [−3.8, 0.0] |
| SFT 1k − SFT 8k | +3.4 [+1.1, +5.7] |
| OPD 1k − OPD 8k | +1.6 [−0.4, +3.6] |
| `base` − SFT 8k | +9.9 [+7.2, +12.6] |
| `base` − OPD 8k | +11.8 [+9.2, +14.5] |
| SFT 8k − teacher | +5.2 [+3.4, +7.1] |
| OPD 8k − teacher | +3.3 [+1.7, +5.0] |

- OPD already reaches a conflict rate of about 7.7% at 1k and changes little after that: the difference between 1k and 8k is not significant.
- The SFT conflict rate falls gradually with more data, by 3.4 points from 1k to 8k. Even at 8k, the SFT conflict rate (8.0%) is about the same as that of OPD 1k (7.7%).
- For both methods, the conflict rate differences between neighboring steps are not significant.

**Limits of interpretation**: these are conflict rates judged by the judge, not human labels. On the 130 human-labeled gold samples, this judge caught only 12 of the 18 human-labeled conflicts ([Evaluation](evaluation.md) Section 5.2), so the absolute conflict rates are too low; they are suited to comparing systems with each other. The judge was validated mainly on errors of the qwen_local kind.

## 5. How the two results relate

The pairwise judge sees only the ad text, not the product information, so it cannot detect content that is made up or that conflicts with the information. An ad that is more specific and more appealing but conflicts with the information can win in pairwise and be judged a conflict by the rubric. This is consistent with what we observe: SFT has a higher win rate and also more conflicts. The smoke tests before training also recorded examples of SFT making up information ([Training](training.md) Section 8).

We tested this after the report was first written (paper Section 6.4, [report](../results/analysis/disagree_test_sft_opd_v1/report.md)). Among products where SFT won both judge orders against OPD at the same scale, the winning SFT ad is judged a conflict in 10.2%, 9.1%, 7.8% and 5.4% of cases at 1k, 2k, 4k and 8k, and on 16 to 28 of these products per scale the OPD ad has none. SFT ads that lost both orders conflict more often, in 9.7% to 13.8% of cases. So the pairwise judge does not prefer ads that conflict with the product, but it does not penalize them either.

A second check (paper Section 6.3, [report](../results/analysis/specificity_test_sft_opd_v1/report.md)) asks whether OPD avoids conflicts simply by saying less. By a lexical proxy that counts numbers and product terms, OPD ads are not less specific than SFT ads. Reweighting OPD's conflict rates to SFT's mix of product terms leaves the gap essentially unchanged: −4.0, −3.0, −1.6 and −1.9 points at 1k to 8k, against −3.7, −3.0, −1.7 and −1.9 before. Finally, with a Holm correction over the eight main tests, quality at 8k and conflicts at 1k and 2k remain significant, while quality at 2k does not ([report](../results/analysis/holm_test_sft_opd_v1/report.md)).

## 6. Limitations

- **Single seed**: each method was trained with only 1 seed; training randomness was not assessed.
- **Single judge**: both evaluations use only DeepSeek; no second judge and no blind human review checked the conclusions on test.
- **Judge coverage**: the pairwise judge does not check facts; the rubric judge misses about a third of the conflicts and was validated mainly on one kind of error.
- **Learning rates at the grid edge**: the chosen learning rates sit at the edge of the searched grids (OPD 2e-6 is the largest value tried, SFT 5e-6 the smallest), so a better learning rate for either method may lie outside the grid, and the SFT–OPD comparison could change with it ([Training](training.md) Section 5).
- **Scale curve**: the curve shows checkpoints from a single training pass, not separate runs trained to convergence at each scale.
- **Scope**: the conclusions apply only to this teacher, these two judges and this task.
- **Judge randomness**: even at temperature 0, about 5% of the decisions change when the same pair is judged again (a concurrency test outside the repository). The product-level bootstrap intervals take this one round of judgments as given and do not separately estimate the variation from rejudging.

## 7. Files and reproduction

| Content | Location |
|---|---|
| Comparison design | [configs/eval/bt/test_sft_opd_v1.toml](../configs/eval/bt/test_sft_opd_v1.toml) |
| Pairs (16,000) and manifest | `data/eval/test/bt_pairs_test_sft_opd_v1.jsonl` |
| Pairwise judge results | `results/pairwise/deepseek41_test_sft_opd_v1/` (results, decisions, metrics, manifest) |
| Bradley–Terry statistics | `results/bt/test_sft_opd_v1/` (metrics.json, report.md, manifest.json) |
| Rubric judge results | `results/rubric/deepseek41_rubric_v1_test/` (results, metrics, manifest) |
| Call logs (local, ignored by git) | `artifacts/pairwise/deepseek41_test_sft_opd_v1/`, `artifacts/rubric/deepseek41_rubric_v1_test/` |

Token usage: pairwise about 14.9 million input and 2 million output; rubric about 10.3 million input and 0.67 million output.

Recompute only the statistics, without calling the API:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_bt.py --design configs/eval/bt/test_sft_opd_v1.toml \
  --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check
```

The rubric statistics can be recomputed from the committed results:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test \
  --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --output /tmp/rubric_check.json
```

The current `metrics.json` was recomputed this way, with exact intervals; the judge decisions (`results.jsonl`) did not change. Calling the judge again is not guaranteed to give the same decisions.
