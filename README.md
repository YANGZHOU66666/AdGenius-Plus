# AdGenius+

**English** | [简体中文](README.zh-CN.md)

AdGenius+ compares two ways of distilling a large teacher (Qwen3.5-397B) into a small student (Qwen3.5-0.8B) that writes short ads for Amazon Office Products listings:

- **SFT**: supervised fine-tuning on ads written by the teacher;
- **OPD**: on-policy distillation, where the student samples its own ads and the teacher scores them token by token.

Both are evaluated with LLM judges that were first calibrated against human labels: a pairwise judge for ad quality, summarized with a Bradley–Terry model, and a rubric judge that checks whether an ad conflicts with the product information (factual accuracy).

📄 Paper: [final report](docs/AdGenius_final_report.pdf) · [first draft](docs/AdGenius_first_draft.pdf) · 🎬 Video: [YouTube](https://youtu.be/o89ZWFwIx38) · [Bilibili](https://www.bilibili.com/video/BV1EpCWzoEoq/) · Full test results: [docs/results.md](docs/results.md)

## Main results

1,000 held-out test products, 10 systems (SFT and OPD checkpoints at 1k/2k/4k/8k training products, the untrained student, the teacher), 32,000 pairwise judgments and 10,000 rubric checks. All runs use **a single training seed**.

| Scale | OPD win rate vs SFT [95% CI] | Conflict rate OPD / SFT | Δ OPD − SFT, points [95% CI] |
|---|---|---|---|
| 1k | 0.486 [0.46, 0.51] | 7.7% / 11.4% | **−3.7** [−5.9, −1.5] |
| 2k | **0.467** [0.44, 0.49] | 7.9% / 10.9% | **−3.0** [−5.2, −0.8] |
| 4k | 0.493 [0.47, 0.52] | 7.5% / 9.2% | −1.7 [−3.7, +0.3] |
| 8k | **0.446** [0.42, 0.47] | 6.1% / 8.0% | −1.9 [−3.8, 0.0] |

A pair counts as 1 when OPD wins in both judge orders and 0.5 when the two orders disagree. Intervals are product-level bootstrap intervals; the Δ intervals are computed exactly. Bold marks results whose interval excludes the no-difference value (0.5 for win rate, 0 for Δ). The 8k Δ interval ends exactly at 0, which the results report calls borderline; that label was added after the results were seen (see [docs/results.md](docs/results.md), Section 1).

- **Quality favors SFT; factual accuracy favors OPD.** Pairwise point estimates favor SFT at every scale, significantly at 2k and 8k. OPD's point estimate of judged conflicts with the product information is lower at every scale, significantly at 1k and 2k, borderline at 8k and not significant at 4k.
- **Most of the gain comes from the first 1k products.** Against the untrained student, SFT 1k and OPD 1k win 0.88 and 0.87 of pairs, and the conflict rate drops from 17.9% to 7.7–11.4%. More data still helps overall, but by less, and some steps show no significant change; OPD's conflict rate does not fall significantly even from 1k to 8k.
- **The teacher is still clearly ahead**: Bradley–Terry score 3.53 versus 2.80 (SFT 8k) and 2.61 (OPD 8k), conflict rate 2.8%.
- **Why the two judges disagree**: the pairwise judge sees only the two ads, not the product, so it cannot catch a claim that conflicts with the product. A follow-up check shows that it does not prefer such ads either. Among products where SFT won both judge orders against OPD, the winning SFT ad conflicts in 10.2%, 9.1%, 7.8% and 5.4% of cases at 1k, 2k, 4k and 8k, while SFT ads that lost both orders conflict more often. The judge simply does not penalize conflicts, so quality and factual accuracy have to be measured separately ([report](results/analysis/disagree_test_sft_opd_v1/report.md)).
- **The trade-off holds up in two further checks.** With a Holm correction over the eight main tests, quality at 8k and conflicts at 1k and 2k stay significant, so both sides of the trade-off remain; quality at 2k does not, with an adjusted p of 0.060 ([report](results/analysis/holm_test_sft_opd_v1/report.md)). OPD's lower conflict rate is also not explained by saying less: by a lexical proxy OPD ads are not less specific than SFT ads, and matching OPD to SFT's mix of product terms leaves the conflict gap essentially unchanged ([report](results/analysis/specificity_test_sft_opd_v1/report.md)).

Differences of 2–5 points could come partly or entirely from training randomness, which one seed cannot rule out. Limitations are listed in Section 6 of [docs/results.md](docs/results.md) and in the paper.

## Judges and their calibration

| Judge | Measures | Human agreement | Details |
|---|---|---|---|
| Pairwise (DeepSeek, both A/B orders) | Which of two ads is better | agreement 83.5% on 100 calibration pairs | [evaluation](docs/evaluation.md), [4-judge comparison](results/pairwise/comparison/report.md) |
| Rubric (DeepSeek) | Does the ad conflict with the product information (`factual_support`) | agreement 0.938, Cohen's κ 0.716 on 130 ads | [evaluation](docs/evaluation.md), [rubric v0.2](docs/rubric.md) |

These agreements are optimistic. All human labels come from one annotator; 15 of the 100 pairwise labels were changed in a model-assisted review; and the rubric rules and the choice of judge were both set on the same 130 ads ([evaluation §5.3](docs/evaluation.md)).

The Bradley–Terry comparison design was committed before any test judgment ([configs/eval/bt/test_sft_opd_v1.toml](configs/eval/bt/test_sft_opd_v1.toml), method in [docs/evaluation.md](docs/evaluation.md)).

## Pipeline

```mermaid
flowchart LR
  A[Amazon Reviews 2023<br/>Office Products] --> B[Splits<br/>calibration 100 / test 1k<br/>train 8k / dev 200]
  B --> C[Calibration set:<br/>ads from 4 generators]
  C --> D[Human labels:<br/>pairwise + rubric]
  D --> E[Choose and freeze judges]
  B --> F[Teacher ads<br/>Qwen3.5-397B]
  F --> G[SFT]
  B --> H[OPD<br/>teacher scores student samples]
  G --> I[Checkpoints at 1k/2k/4k/8k]
  H --> I
  I --> J[Generate on test]
  E --> K[Pairwise judge → Bradley–Terry]
  E --> L[Rubric judge → conflict rates]
  J --> K
  J --> L
```

## Repository layout

```text
src/adgenius/   shared LLM client and product rendering (shared/), judges and statistics (eval/)
scripts/        data preparation, generation, judging, BT summaries; training in sft/, opd/, formal/
tools/          local web workbenches for human pairwise and rubric labels
configs/        model endpoints (models.toml), judge configs and BT designs (eval/)
prompts/        judge prompts
metadata/       JSON schemas for the shared record formats
data/           splits, products, calibration (gold) set, training data, test pairs
results/        per-item judge results, metrics and reports; training outputs and generations
docs/           methods, reports, the final report and the first draft
tests/          offline tests
```

`artifacts/` (call logs, caches, checkpoints), `deprecated/` (retired pilots and older data) and `.env` stay local and are not in Git. A data index is in [data/README.md](data/README.md) and a results index in [results/README.md](results/README.md).

## Documentation

Each document is available in English and Chinese.

| Document | Covers |
|---|---|
| [Data](docs/data.md) | Source data, splits, training data, teacher ads, ID joins, what can be rebuilt |
| [Evaluation](docs/evaluation.md) | Gold set, human labels, judges and their calibration, test design, Bradley–Terry, decision rules |
| [Rubric](docs/rubric.md) | The `factual_support` labeling rule and its edge cases |
| [Training](docs/training.md) | SFT and OPD settings, learning-rate selection, formal training, engineering notes, scripts |
| [Results](docs/results.md) | Full test results |
| [Development](docs/development.md) | Repository layout, Git boundary, record formats, calling models from code, tests |

## Quick start

Python 3.11+.

```bash
python -m venv .venv && .venv/bin/python -m pip install -e .
```

These checks need no API key and no network:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

Recompute the test Bradley–Terry scores from the committed judge results (about 5 seconds):

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_bt.py --design configs/eval/bt/test_sft_opd_v1.toml --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check
```

Recompute the test conflict rates and their intervals from the committed rubric results:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --output /tmp/rubric_check.json
```

`validate_gold_data.py` re-checks the calibration data, the human labels and the agreement statistics. All test generations, judge results and metrics are committed, so you can analyze them without calling any model.

## Calling models

Copy `.env.example` to `.env` and fill in the keys you need. Scripts load `.env` explicitly; endpoints are in [configs/models.toml](configs/models.toml).

| Alias | Provider / variable | Used for |
|---|---|---|
| `deepseek` | DeepSeek, `DEEPSEEK_API_KEY` | pairwise and rubric judge (default) |
| `qwen397b` | Alibaba Cloud Model Studio, `DASHSCOPE_API_KEY` | teacher ads |
| `qwen`, `claude`, `gpt6_luna` | Alibaba Cloud Model Studio, Anthropic, OpenAI | candidate judges in calibration |
| `gemma_31b`, `glm53_flash`, `longcat`, `qwen_local` | Google, Zhipu, LongCat, local Ollama | calibration ad generators |
| — | Tinker, `TINKER_API_KEY` | teacher log-probs during OPD |

```bash
PYTHONPATH=src .venv/bin/python scripts/llm_smoke.py --model deepseek
```

## Reproducing the experiments

| Step | Entry point | Docs |
|---|---|---|
| Data splits and products | `scripts/build_data_split.py`, `build_test_products.py`, `build_train_split.py` | [data](docs/data.md) |
| Calibration ads and pairs | `scripts/generate_candidates.py`, `build_candidate_pairs.py` | [evaluation §2](docs/evaluation.md) |
| Human labeling | `tools/pairwise_annotation.py`, `tools/rubric_annotation.py` | [evaluation §3](docs/evaluation.md) |
| Judge calibration | `scripts/evaluate_pairwise.py`, `evaluate_rubric.py`, `compare_rubric.py` | [evaluation §4–5](docs/evaluation.md) |
| Teacher data | `scripts/generate_teacher_data.py`, `generate_teacher_test.py` | [data §7](docs/data.md), [evaluation §6](docs/evaluation.md) |
| SFT / OPD training (Colab GPU) | `scripts/build_training_prompts.py`, `dev_generate.py`, `import_generation_outputs.py`, `scripts/sft/`, `scripts/opd/`, `scripts/formal/` | [training](docs/training.md), [training report](results/training/formal_v1_report.md) |
| Test evaluation | `scripts/build_bt_pairs.py`, `evaluate_pairwise.py`, `summarize_bt.py`, `evaluate_rubric.py --candidates`, `summarize_rubric.py` | [evaluation §6–9](docs/evaluation.md), [results](docs/results.md) |

Developer notes (file layout, Git boundary, input/output contract, record formats, calling the client from code) are in [docs/development.md](docs/development.md).

## Data and license

- Code: [MIT](LICENSE).
- Our human labels, judge results, metrics, reports and documents: [CC BY 4.0](LICENSE-DATA.md).
- Product information comes from the Office Products metadata of **Amazon Reviews 2023** (Hou et al., 2024, [arXiv:2403.03952](https://arxiv.org/abs/2403.03952)) and is not covered by our licenses; ads written by third-party models may also be subject to the providers' terms. See [LICENSE-DATA.md](LICENSE-DATA.md), which also has citation entries.

## Authors

Zhou Yang and Chengkai Fang · CS 289A, UC Berkeley, Fall 2026.
