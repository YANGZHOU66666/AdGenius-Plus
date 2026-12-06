# OPD learning-rate and beta selection (dev, 2026-11-23)

Experiment `opd_lr_sweep_v1`: the OPD learning-rate selection. The selection rules were fixed before any judge result was seen. Their text as fixed at the time is in `evaluation.rules` of [manifest.json](manifest.json); a summary is in [docs/training.md](../../../docs/training.md) §5.

## Conclusion

**Selected: `beta=0.5` (generalized JSD), `lr=2e-6`.**

| Step | Result |
|---|---|
| Within beta=1 | lr=2e-6 wins (win rate 0.695 against 5e-7 and 0.768 against 1e-6; neither CI contains 0.5) |
| Within beta=0.5 | lr=2e-6 wins (win rate 0.765 against 5e-7 and 0.593 against 1e-6; neither CI contains 0.5) |
| Final match | beta=0.5 lr=2e-6 against beta=1 lr=2e-6: win rate **0.62**, 95% CI [0.5625, 0.6775]. The CI does not contain 0.5, so the "tie goes to beta=1" rule does not apply |

**Note: for both betas the largest learning rate in the grid, 2e-6, wins. The optimum may lie above 2e-6.** By the rules, 2e-6 is still selected. Whether to also try 4e-6 before formal training is up to you (see the end).

## Settings

| Item | Value |
|---|---|
| Student | Qwen3.5-0.8B (text-only checkpoint `Qwen3_5ForCausalLM`) |
| Teacher | Tinker `Qwen/Qwen3.5-397B-A17B`. beta=1 uses only the logprob of the actual token; beta=0.5 also takes the teacher's top-1 |
| Training data | The first 1k prompts of `data/train/v1` (commit `f98a45f`) in order, 4 samples each, shuffled within blocks by seed |
| Per step | 40 prompts × 4 = 160 sequences, 25 steps in total. The plan specified 32 prompts per step; 40 makes the 1k/2k/4k/8k boundaries fall on whole steps |
| Optimization | AdamW (fused), `constant_with_warmup` (3 warmup steps), bf16, gradient checkpointing, `loss_top_k=1`, temperature 1.0, `max_completion_length=128`, seed 20261123 |
| dev generation | 200 dev products, vLLM greedy decoding (temperature 0), at most 200 tokens, `enable_thinking=False` |
| Judging | The repo's `scripts/evaluate_pairwise.py`: DeepSeek (deepseek-flash), pairwise-v0.2, ad text only, judged once in each order (AB/BA) |
| Hardware and software | Colab NVIDIA A100-SXM4-40GB, driver 580.82.07; torch 2.13.0, vllm 0.30.0, trl 1.18.0, transformers 5.23.0, accelerate 1.15.0, tinker 0.40.0 |

## Scoring rules (fixed before judging)

- **The denominator is always all 200 dev products.** For each product, A's score is the share of successful judgments that A won (0, 0.5 or 1).
- **Identical texts:** scored 0.5 without calling the judge. **One side empty:** the non-empty side wins. **Both judgments fail:** scored 0.5 (did not happen in this run).
- **Truncated outputs are judged as they are.** The truncation rate is reported separately.
- **No model output is regenerated** (greedy decoding, one generation per product). Only judge calls may be retried.
- **Within a group:** each learning rate's score is the mean of its win rates in its two comparisons. The top one wins, unless its bootstrap 95% CI against the second contains 0.5; then the smaller of the two learning rates is taken. **Between groups:** the two group winners play each other; if the CI contains 0.5, beta=1 is taken.
- **Bootstrap:** 10000 resamples over products, seed 20261123.

## Judge results

| Comparison (A vs B) | A win rate | 95% CI | Products where AB/BA disagree | Scored directly by rule |
|---|---:|---|---:|---:|
| beta=1: 5e-7 vs 1e-6 | 0.555 | [0.495, 0.6175] | 40 | 2 (identical texts) |
| beta=1: 5e-7 vs 2e-6 | 0.305 | [0.25, 0.36] | 44 | 0 |
| beta=1: 1e-6 vs 2e-6 | 0.2325 | [0.185, 0.2825] | 41 | 0 |
| beta=0.5: 5e-7 vs 1e-6 | 0.295 | [0.24, 0.35] | 43 | 1 |
| beta=0.5: 5e-7 vs 2e-6 | 0.235 | [0.185, 0.2875] | 36 | 0 |
| beta=0.5: 1e-6 vs 2e-6 | 0.4075 | [0.35, 0.4675] | 46 | 1 |
| **Final: beta=1 2e-6 vs beta=0.5 2e-6** | **0.38** | **[0.3225, 0.4375]** | 50 | 0 |

Mean scores within groups:

| Learning rate | beta=1 | beta=0.5 |
|---|---:|---:|
| 5e-7 | 0.430 | 0.265 |
| 1e-6 | 0.339 | 0.556 |
| 2e-6 | **0.731** | **0.679** |

- **Judge stability:** 2792 DeepSeek calls over the 7 comparisons, none failed. AB/BA verdicts disagree on 18–25% of products; these count half to each side.
- **beta=1 is not monotonic:** 1e-6 is worse than 5e-7 (win rate 0.555, CI lower bound 0.495, which just contains 0.5). Only 2e-6 is clearly better. 1e-6 is the run that was rerun with the fixed proxy, and its random sampling during training also differs. This does not affect the selection, but it shows that within-group differences with a single seed are noisy.

## Guardrail metrics (200 dev outputs, descriptive only, not used for selection)

| System | Mean words | Over 35 words | Truncated | Empty |
|---|---:|---:|---:|---:|
| 397B teacher (reference) | 26.7 | 0 | – | 0 |
| Untrained student | 51.0 | 154 | 3 | 0 |
| beta=1 lr=5e-7 | 19.5 | 5 | 5 | 0 |
| beta=1 lr=1e-6 | 16.7 | 4 | 5 | 0 |
| beta=1 lr=2e-6 | 17.9 | 3 | 0 | 0 |
| beta=0.5 lr=5e-7 | 18.0 | 4 | 2 | 0 |
| beta=0.5 lr=1e-6 | 16.8 | 2 | 0 | 0 |
| **beta=0.5 lr=2e-6 (selected)** | **25.2** | **2** | **0** | **0** |

The selected setting is closest to the teacher in length and has no truncation. Example (`train_product_708999`):

- **Teacher:** Organize family life with this 4-piece magnetic dry erase calendar set. The 17x12" monthly and weekly boards include markers, an eraser, and magnets for easy fridge mounting.
- **Untrained student:** The 4-Board Magnetic Dry Erase Calendar Bundle for your fridge is a family planner that keeps your schedule organized. Featuring 17x12" whiteboards with colorful designs, this set includes 8 fine-tip markers… (truncated at the limit)
- **beta=1 lr=2e-6:** Keep your family's daily routines organized with this 17x12" magnetic whiteboard. Use it to track family chores, schedule events, and plan meals.
- **beta=0.5 lr=2e-6:** Organize your fridge with this 17x12" magnetic dry-erase calendar bundle. Featuring monthly, weekly, and daily planners, it helps you keep track of family life and chores.

## Training records

| Run | Training time | Per step (approx.) | Tokens sent to Tinker |
|---|---:|---:|---:|
| beta=1 lr=5e-7 | 25.5 min | 60 s | 3.28M |
| beta=1 lr=1e-6 (failed at step 14) | – | – | 1.92M (discarded) |
| beta=1 lr=1e-6 (rerun) | 19.9 min | 47 s | 3.26M |
| beta=1 lr=2e-6 | 19.7 min | 46 s | 3.25M |
| beta=0.5 lr=5e-7 | 19.6 min | 46 s | 3.27M |
| beta=0.5 lr=1e-6 | 19.6 min | 46 s | 3.26M |
| beta=0.5 lr=2e-6 | 19.5 min | 46 s | 3.25M |

Peak GPU memory 24.7–27.5 GB. No run's checkpoints were kept (formal training trains from scratch with the selected settings).

## Cost

| Item | Usage | Cost |
|---|---|---|
| Colab A100 | This session 19:43–22:49, 66.24 → 45.48 CU | 20.8 CU |
| Colab (two earlier sessions that were reclaimed) | 71.46 → 66.24 CU | 5.2 CU (wasted) |
| Tinker | 21.49M tokens (of which 1.92M discarded) | About $15.5 at the measured $0.72/M; the Tinker bill is authoritative |
| DeepSeek | 2792 calls; input 1.23M (of which 0.55M cache hits), output 0.17M | About $0.41 (at peak prices) |

## Issues during the run

1. **Colab reclaiming the session:** the two earlier sessions were reclaimed after about 22 minutes. Training ran in a background process detached from the notebook cell, so the kernel looked idle. The fix: the cell now keeps running until all training is done, and a watchdog checks every 10 minutes. It pulls back finished runs, and if the session is lost, it reruns only the missing runs. No session was reclaimed after that.
2. **beta=1 lr=1e-6 failed at step 14:** the teacher was missing 44 of 462 positions. The proxy located the start of the answer by the "last occurrence of the assistant header", so it picked the wrong position whenever the student output contained another conversation header. Fix: use the first occurrence instead; if the answer has any gap, rescore the whole sequence and log it. The rerun with the fixed proxy succeeded, and no run triggered the fallback. When there is no leak, the old and new proxies give identical outputs, so the runs finished earlier with the old proxy are not affected.
3. **Per-group token limit:** raised from 12.5M to 15M so that reruns do not hit the limit.

## Deviations from the plan

- **40 prompts × 4 samples per step**; the plan specified 32 prompts. This makes every 1k prompts exactly 25 steps, so 1k/2k/4k/8k all fall on whole steps.
- **The within-group score is the mean win rate over the two comparisons**; the plan's text says "wins the most". With 3 candidates the two give the same ranking.
- **The selected run's 1k checkpoint was not kept**, so it cannot be resumed to 8k as in step 5 of §5 of the plan. Formal training trains from scratch with the same settings.
- Both betas were swept. If the between-group match cannot separate them, beta=1 is taken.

## Files

| Content | Location |
|---|---|
| dev outputs of the 7 models (GenerationResult v1.1) | [generations/](generations/) |
| CandidatePairs sent to the judge, and products scored directly by rule | [pairs/](pairs/) |
| Training records of each run (hyperparameters, per-step loss, time, Tinker usage, proxy version) | [runs/](runs/) |
| Selection result | [selection.json](selection.json) |
| Experiment manifest (inputs, rules, judge runs, environment, cost, relocation notes) | [manifest.json](manifest.json) |
| DeepSeek judge results | [results/pairwise/opd_sweep_dev_*](../../pairwise/) |
| Scripts (repo version; differences from the version that ran are in [docs/training.md](../../../docs/training.md) §13) | [scripts/opd/lr_sweep/](../../../scripts/opd/lr_sweep/), training code in [scripts/opd/](../../../scripts/opd/) |
| Local (not in Git): training and generation logs, VM archive, frozen prompts, the code that actually ran | `artifacts/train/opd_lr_sweep_v1/` |
| Local (not in Git): judge call logs | `artifacts/pairwise/opd_sweep_dev_*/calls.jsonl` |

**Proxy version**: for beta=1, lr=5e-7 and lr=2e-6 were served by the proxy before the fix; the other 4 runs were served by the fixed proxy. When no conversation header leaks, the two give identical outputs. The proxy before the fix makes training fail as soon as it meets a leak, and both of these runs finished normally, so they did not meet a leak. The code hash in `run_report.json` was taken when the report was written at the end of training and cannot tell the proxy version; use `teacher.proxy_version` in each run's manifest.

## To do

1. **Whether to also try lr=4e-6 (beta=0.5):** 2e-6 is at the edge of the grid. One run takes about 32 minutes, 4 CU and about $2.4 of Tinker; judging costs about $0.1.
2. **Formal training:** periodically save the full state (about 9 GB) to Drive so training can resume, and save the final weights (bf16, about 1.6 GB).
3. **Training code:** the scripts are now in [scripts/opd/](../../../scripts/opd/). The frozen prompts can be rebuilt with `scripts/build_training_prompts.py` to the original hash.
