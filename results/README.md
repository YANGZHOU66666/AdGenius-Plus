# results/

Per-item judge results, metrics, reports and training outputs shared in Git. Full call journals stay local under `artifacts/<pairwise|rubric>/<run_id>/`. Methods are in [docs/evaluation.md](../docs/evaluation.md) and [docs/training.md](../docs/training.md); the main findings are in [docs/results.md](../docs/results.md).

## Judge calibration on the gold set

| Path | Contents |
|---|---|
| `pairwise/{deepseek41,qwen37,claude55,gpt6_luna}_gold_v2/` | Four pairwise judges on the 100 gold pairs: `results.jsonl` (AB and BA), `decisions.jsonl`, `manifest.json` |
| `pairwise/comparison/` | Agreement of the four pairwise judges with the human labels: `report.md`, `metrics.json`, `manifest.json` |
| `rubric/{deepseek41,qwen37,claude55,gpt6_luna}_rubric_v1/` | Four rubric judges on the 130 gold ads: `results.jsonl`, `manifest.json` |
| `rubric/comparison/` | Agreement of the four rubric judges with the human labels: `metrics.json`, `manifest.json` |

## Test evaluation

| Path | Contents |
|---|---|
| `pairwise/deepseek41_test_sft_opd_v1/` | DeepSeek judgments of the 16,000 test pairs: `results.jsonl`, `decisions.jsonl`, `metrics.json`, `manifest.json` |
| `bt/test_sft_opd_v1/` | Bradley–Terry scores and per-comparison win/tie/loss: `metrics.json`, `report.md`, `manifest.json` |
| `rubric/deepseek41_rubric_v1_test/` | `factual_support` judgments of all 10,000 test ads and conflict rates per system: `results.jsonl`, `metrics.json`, `manifest.json` |

## Supplementary analyses (paper Appendix D)

Three analyses that reuse the test judgments above, with no new model calls. Each folder holds `metrics.json` and `report.md`.

| Path | Contents |
|---|---|
| `analysis/holm_test_sft_opd_v1/` | Two-sided p-values and Holm correction for the eight main OPD-vs-SFT tests, plus the conflict differences with quote-less conflict verdicts counted as no conflict, [report](analysis/holm_test_sft_opd_v1/report.md) |
| `analysis/specificity_test_sft_opd_v1/` | Lexical specificity proxy per system and the conflict gap reweighted to SFT's product-term mix, [report](analysis/specificity_test_sft_opd_v1/report.md) |
| `analysis/disagree_test_sft_opd_v1/` | Conflict rates of winning and losing ads in the same-scale OPD-vs-SFT comparisons, [report](analysis/disagree_test_sft_opd_v1/report.md) |

## Training

| Path | Contents |
|---|---|
| `training/opd_lr_sweep_v1/` | OPD learning-rate and beta selection on 200 dev products: dev generations, pairs, per-run manifests, `selection.json`, [report](training/opd_lr_sweep_v1/report.md) |
| `training/sft_lr_sweep_v1/` | SFT learning-rate selection, same layout, [report](training/sft_lr_sweep_v1/report.md) |
| `pairwise/{opd,sft}_sweep_dev_*/` | DeepSeek judge runs for the two selections |
| `training/{sft,opd}_formal_v1/` | Formal runs: `generations/{test,dev}/scale_{1k,2k,4k,8k}.jsonl`, `training_log.jsonl`, `drive_checkpoints.json`, `manifest.json` |
| `training/test_references_v1/` | Test generations of the untrained student and the 397B teacher |
| `training/formal_v1_report.md` | [Formal training report](training/formal_v1_report.md) |

Recompute the test metrics from the committed results (no API calls):

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_bt.py --design configs/eval/bt/test_sft_opd_v1.toml --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check
```

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --output /tmp/rubric_check.json
```

Recompute the supplementary analyses (no API calls; each writes to `results/analysis/<name>_test_sft_opd_v1/`, or to `--output-dir`):

```bash
PYTHONPATH=src .venv/bin/python scripts/analysis/holm.py --output-dir /tmp/holm_check
```

```bash
PYTHONPATH=src .venv/bin/python scripts/analysis/specificity.py --output-dir /tmp/specificity_check
```

```bash
PYTHONPATH=src .venv/bin/python scripts/analysis/disagree.py --output-dir /tmp/disagree_check
```
