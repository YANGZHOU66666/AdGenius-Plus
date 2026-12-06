# SFT learning-rate selection (dev, 2026-11-24)

Experiment `sft_lr_sweep_v1`: the SFT learning-rate selection. The selection rules were fixed before any judge result was seen and are the same as for [the OPD selection](../opd_lr_sweep_v1/report.md). Their text as fixed at the time is in `evaluation.rules` of [manifest.json](manifest.json); a summary is in [docs/training.md](../../../docs/training.md) §5.

## Conclusion

**By the rules, learning rate 5e-6 is selected.** But on dev the three learning rates **cannot be clearly told apart**:

| Learning rate | Mean win rate (mean of two comparisons) |
|---|---:|
| 5e-6 | 0.506 |
| **1e-5** | **0.520** (first) |
| 2e-5 | 0.474 |

- The first, 1e-5, has a win rate of 0.515 against the second, 5e-6 (that is, 5e-6 against 1e-5 is 0.485). The 95% confidence interval [0.46, 0.57] contains 0.5, so by the rules this is a tie and the smaller of the two, **5e-6**, is selected.
- The confidence intervals of **all** three comparisons contain 0.5. No two learning rates differ reliably.
- 5e-6 is exactly the lower edge of the grid. It was selected because ties go to the smaller value, not because it is clearly best. By the rules fixed in advance, the grid is not extended.

## Settings

| Item | Value |
|---|---|
| Student | Qwen3.5-0.8B (text-only checkpoint), full-parameter training, fp32 master weights + bf16 |
| Data | The first 1k products of `data/train/v1`: prompts byte-identical to gold, teacher data and OPD; the targets are the frozen 397B teacher ads |
| Order | Exactly as in OPD: by rank, shuffled within 4 blocks with seed 20261123; the first 5 products match OPD |
| Loss | Cross-entropy only on the teacher ad and the end token (checked locally against TRL's preprocessing); thinking off |
| Per step | 40 examples (micro batch 4 × accumulation 10), 25 steps in total; constant learning rate after 3 warmup steps |
| Optimization | AdamW (fused), gradient checkpointing, `max_length=2048`, sequential sampling (`SequentialSampler`) |
| dev generation | 200 dev products, vLLM greedy decoding, at most 200 tokens, same as OPD |
| Judging | The repo's `scripts/evaluate_pairwise.py`: DeepSeek (deepseek-flash), pairwise-v0.2, ad text only, once in each order (AB/BA) |
| Hardware and software | Colab NVIDIA L4 (23 GB), driver 580.82.07; torch 2.13.0, vllm 0.30.0, trl 1.18.0, transformers 5.23.0 |

## Judge results

| Comparison (A vs B) | A win rate | 95% CI | A wins in both orders | B wins in both orders | Verdicts disagree | A win rate, consistent verdicts only |
|---|---:|---|---:|---:|---:|---:|
| 5e-6 vs 1e-5 | 0.485 | [0.43, 0.54] | 60 | 66 | 74 | 0.476 |
| 5e-6 vs 2e-5 | 0.5275 | [0.4675, 0.585] | 77 | 66 | 57 | 0.538 |
| 1e-5 vs 2e-5 | 0.525 | [0.4675, 0.5825] | 75 | 65 | 60 | 0.536 |

- 1200 DeepSeek calls, none failed. No product needed to be scored directly by rule (no identical or empty texts).
- The two verdicts disagree on 29–37% of products, far more than the 18–25% in the OPD sweep. The three models' outputs are very close, and on many products the judge mostly follows position.
- Counting only products where the two verdicts agree, the ranking is the same, and again no learning rate is clearly better.

## Training and guardrail metrics

| Learning rate | Training time | Per step | Peak GPU memory | Loss: start → last 5 steps | dev mean words | Over 35 words | Truncated |
|---|---:|---:|---:|---|---:|---:|---:|
| Untrained student | – | – | – | – | 51.0 | 154 | 3 |
| 5e-6 | 329 s | 13 s | 14.8 GB | 1.74 → 1.19 | 26.1 | 5 | 0 |
| 1e-5 | 331 s | 13 s | 14.8 GB | 1.74 → 1.23 | 25.8 | 3 | 0 |
| 2e-5 | 331 s | 13 s | 14.8 GB | 1.74 → 1.33 | 26.2 | 3 | 0 |
| 397B teacher (reference) | – | – | – | – | 26.7 | 0 | – |

- All three learning rates bring the length from 51 words down to the teacher's level (about 26 words). None has truncated outputs, and none diverges.
- The larger the learning rate, the higher the final training loss (1.19 → 1.23 → 1.33). With only 25 steps, a larger learning rate makes larger updates and may already be overshooting. In the judge results 2e-5 is also slightly worse, but the gap is within the error.
- Example (`train_product_708999`, magnetic calendar whiteboard):
  - **5e-6:** Organize your fridge with this 17x12 magnetic dry-erase calendar set. Includes monthly, weekly, daily planners, six fine-tip markers, and an eraser for clear, stain-free writing.
  - **1e-5:** Organize your fridge with this 17x12 magnetic whiteboard set featuring 17 fine-tip markers, erasers, and a monthly weekly daily calendar. …
  - **2e-5:** Organize your family fridge with this 17x12" magnetic calendar set featuring six fine markers and an eraser. …

  The 1e-5 ad gives the number of markers as 17. The main judge does not check facts; this kind of error needs the later rubric evaluation.

## Comparison with the OPD sweep

- Same prompts, same data order, same dev generation settings and judging rules.
- The three OPD learning rates differ clearly (the strongest within-group comparison has a win rate of 0.77), while the three SFT learning rates differ very little. No difference between the SFT learning rates is significant in this range. With one seed and 200 dev products this does not show that SFT is insensitive to the learning rate, and 5e-6 is the smallest value tried.

## Cost and time

| Item | Usage |
|---|---|
| Colab L4 | 02:19–03:06, including setup, a small test and the 3 runs; 45.48 → 44.04 CU, **1.44 CU** in total |
| DeepSeek | 1200 calls; 0.55 million input tokens (of which 0.23 million cache hits), 0.075 million output tokens; about **$0.19** (at peak prices) |
| Tinker | Not needed |
| Time | About 1 minute to get an L4; small test 8 minutes; 3 runs 27 minutes in total (about 9 minutes each: 6 minutes training, 3 minutes dev generation); judging about 10 minutes |

## Issues during the run

1. **SFTTrainer shuffles data by default (fixed)**: a local check found that even with `shuffle_dataset=False`, transformers still shuffles data with `RandomSampler` by default. `shuffle_dataset` only controls whether the dataset is shuffled once before training. Changed to `train_sampling_strategy="sequential"`, with a sampler check before training starts that raises an error if sampling is not sequential. All three runs on the VM confirmed `SequentialSampler`. OPD's `ServerDistillationTrainer` uses TRL's own `RepeatSampler`, where `shuffle_dataset=False` does take effect, so **the order in the OPD sweep was not affected**. The issue matters little for the 1k sweep (each example is used once anyway), but it must be fixed for formal training. Otherwise the 1k/2k/4k/8k checkpoints would no longer correspond to "only the first N products".
2. **Preventing reclaiming**: same approach as OPD. The cell keeps running until training ends, and a watchdog syncs every 10 minutes. If Colab cannot be reached, the check is skipped and not treated as reclaimed. This session was never reclaimed, and after everything finished the watchdog stopped the L4 automatically.
3. **The first L4 request returned Service Unavailable**; the second request, 1 minute later, succeeded.

## Deviations from the plan

- **40 examples per step**; the plan specified 32. This makes every 1k examples exactly 25 steps, so 1k/2k/4k/8k all fall on whole steps, as in OPD.
- **The score is the mean win rate over the two comparisons**; the plan's text says "wins the most". With 3 candidates the two give the same ranking.
- **No run's checkpoints were kept**; formal training trains from scratch with the selected learning rate.

## Files

| Content | Location |
|---|---|
| dev outputs of the 3 runs (GenerationResult v1.1) | [generations/](generations/); the untrained student's outputs are shared with OPD: [opd_lr_sweep_v1/generations/base.jsonl](../opd_lr_sweep_v1/generations/base.jsonl) |
| CandidatePairs sent to the judge, and products scored directly by rule | [pairs/](pairs/) |
| Training records of each run (hyperparameters, per-step loss, time, sampler, hashes) | [runs/](runs/) |
| Selection result | [selection.json](selection.json) |
| Experiment manifest (inputs, rules, judge runs, environment, cost, relocation notes) | [manifest.json](manifest.json) |
| DeepSeek judge results | [results/pairwise/sft_sweep_dev_*](../../pairwise/) |
| Scripts (repo version; differences from the version that ran are in [docs/training.md](../../../docs/training.md) §13) | [scripts/sft/](../../../scripts/sft/), [scripts/sft/lr_sweep/](../../../scripts/sft/lr_sweep/) |
| Local (not in Git): training logs, VM archive, SFT examples, the code that actually ran | `artifacts/train/sft_lr_sweep_v1/` |
| Local (not in Git): judge call logs | `artifacts/pairwise/sft_sweep_dev_*/calls.jsonl` |

The vLLM dev generation logs were not synced before the VM stopped and were not kept; the dev outputs themselves are complete.

## To do

1. **Formal training**: learning rate 5e-6, 1 seed (20261123, same as OPD), trained from scratch to 8k (200 steps), with weights saved at 1k, 2k, 4k, 8k. Keep `train_sampling_strategy="sequential"` and the sampler check before training.
