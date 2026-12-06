# SFT and OPD formal training report (2026-11-24)

This report covers only the training process and descriptive statistics of the outputs. **It contains no judge evaluation**; the test evaluation design is not decided yet. The plan is in [docs/training.md](../../docs/training.md), engineering lessons in [docs/training.md §9](../../docs/training.md).

## Conclusion

Formal training is complete for both methods, and all outputs are present:

| | SFT ([sft_formal_v1](sft_formal_v1/manifest.json)) | OPD ([opd_formal_v1](opd_formal_v1/manifest.json)) |
|---|---|---|
| Settings | learning rate 5e-6 | `beta=0.5`, learning rate 2e-6 |
| Training | 200 steps (8k products, 40 examples per step), in one run with no interruption or resume | 200 steps (8k prompts × 4 samples, 160 sequences per step), in one run with no interruption or resume |
| Full checkpoints on Drive | 8/8 (steps 25–200, one every 25 steps) | 8/8 (steps 25–200, one every 25 steps) |
| Outputs | 4 scales × (test 1000 + dev 200) | 4 scales × (test 1000 + dev 200) |

Reference systems ([test_references_v1](test_references_v1/manifest.json)): the untrained student and the 397B teacher, 1000 test outputs each.

## Settings (fixed in advance)

| Item | Value |
|---|---|
| Student | Qwen3.5-0.8B (text-only checkpoint), full-parameter training, fp32 master weights + bf16 mixed precision |
| Data | The 8,000 products of `data/train/v1`, in the same order as in learning-rate selection (by rank, shuffled within four blocks with seed 20261123) |
| Seed | 20261123 only, for both methods |
| Schedule | Constant learning rate after 3 warmup steps, AdamW (fused) |
| Checkpoints | Full resume state saved every 25 steps (every 1k products); 1k/2k/4k/8k correspond to steps 25/50/100/200 |
| Generation | Each scale's checkpoint converted to bf16, vLLM greedy decoding, at most 200 tokens, thinking off; 1000 test products, 200 dev products |
| Hardware | OPD: Colab A100-SXM4-40GB; SFT: Colab L4 (23 GB). torch 2.13.0, vllm 0.30.0, trl 1.18.0, transformers 5.23.0 |
| SFT sampling | Sequential sampling enforced (`train_sampling_strategy="sequential"`); the sampler is checked before training |

**Deviation from the plan**: the length limit for training and generation was raised from 2048 to 4096. The prompt at training-set rank 1543 has 2307 tokens, and the longest test prompt has 1968 tokens. The old limit would have crashed OPD mid-run and made SFT truncate or drop examples. Outputs for prompts that fit in 2048 are not affected.

## Descriptive statistics of the outputs

| System | test mean words | test over 35 words | test truncated | dev mean words | dev over 35 words |
|---|---:|---:|---:|---:|---:|
| Untrained student | 50.2 | 716 | 21 | – | – |
| SFT 1k | 25.4 | 13 | 0 | 26.0 | 4 |
| SFT 2k | 24.8 | 3 | 0 | 25.0 | 0 |
| SFT 4k | 27.6 | 29 | 0 | 28.0 | 6 |
| SFT 8k | 26.1 | 7 | 0 | 26.5 | 0 |
| OPD 1k | 25.0 | 11 | 1 | 25.5 | 2 |
| OPD 2k | 25.1 | 13 | 1 | 25.5 | 2 |
| OPD 4k | 26.5 | 15 | 0 | 26.4 | 4 |
| OPD 8k | 26.5 | 16 | 0 | 26.9 | 2 |
| 397B teacher | 26.6 | 7 | 0 | 26.7 | 1 |

No output is empty. Truncated outputs keep their text and are marked `truncated`. Both methods bring the length down from about 50 words to the teacher's level (about 26 words) already at 1k. These numbers describe only length and format, not ad quality. The untrained student's dev outputs are in [opd_lr_sweep_v1/generations/base.jsonl](opd_lr_sweep_v1/generations/base.jsonl).

## Training curves (mean over every 25 steps, i.e. every 1k products)

| Scale interval | SFT loss | OPD loss | OPD student sample length (tokens) |
|---|---:|---:|---:|
| 0–1k | 1.313 | 0.0765 | 36.9 |
| 1k–2k | 1.125 | 0.0694 | 37.2 |
| 2k–3k | 1.065 | 0.0682 | 37.6 |
| 3k–4k | 1.036 | 0.0669 | 37.5 |
| 4k–5k | 1.002 | 0.0662 | 37.9 |
| 5k–6k | 0.998 | 0.0656 | 37.7 |
| 6k–7k | 0.973 | 0.0645 | 38.2 |
| 7k–8k | 0.979 | 0.0645 | 37.8 |

- SFT loss is the cross-entropy of imitating the teacher's ads. OPD loss is the gap between the student and teacher distributions (generalized JSD with beta=0.5). The two cannot be compared directly.
- Both curves fall fastest in the first 2k, then flatten. Neither diverges.
- SFT: 48 minutes of training, 13.4 seconds per step, peak GPU memory 15.5 GB. OPD: 2 hours 40 minutes of training, 46.9 seconds per step, peak GPU memory 28.6 GB.
- Per-step records are in each run's `training_log.jsonl`.

## File locations

| Content | Location |
|---|---|
| Outputs (GenerationResult v1.1) | `{sft,opd}_formal_v1/generations/{test,dev}/scale_{1k,2k,4k,8k}.jsonl` |
| Test outputs of the reference systems | `test_references_v1/generations/test/{teacher_qwen397b,student_untrained}.jsonl` |
| Settings, hashes, timeline, issue log | `manifest.json` in each directory |
| Per-step training records | `{sft,opd}_formal_v1/training_log.jsonl` |
| Size and md5 of every file on Drive | `{sft,opd}_formal_v1/drive_checkpoints.json` |
| Raw logs, VM state, the code that actually ran (not in Git) | `artifacts/train/{sft,opd}_formal_v1/`; smoke tests in `artifacts/train/formal_smoke_v1/`; 397B call logs in `artifacts/generation/teacher_qwen397b_test_v1/` |

**Google Drive (`gdrive:adgenius_checkpoints/`)**

| Content | SFT (`sft_formal_v1/`, 78.5 GB) | OPD (`opd_formal_v1/`, 74.0 GB) |
|---|---|---|
| Full checkpoints `full/step_0025 … step_0200` | 8/8 | 8/8 |
| bf16 inference weights `weights_bf16/scale_*` | 1k, 2k, 4k, 8k all complete | **Only 8k complete**; 1k, 2k, 4k did not finish uploading because of rate limits (missing `model.safetensors`) |
| Outputs and logs `outputs/`, `logs/` | Complete | Complete |

The 3 missing OPD bf16 copies do not affect the results: generation used the copies on the VM. If needed, they can be re-exported from the fp32 checkpoints on Drive with the same conversion (the conversion is deterministic, but the result has not been compared bit by bit with the lost files).

## Cost

| Item | Usage |
|---|---|
| Colab | 90.5 CU in this round (244.0 → 153.6), including smoke tests, idle time waiting for Drive, and the two formal training runs |
| Tinker | OPD formal training: 2,000 requests, 32,000 sequences, 26.12 million tokens; about 26.8 million tokens including smoke tests, about $17 (Tinker console estimate: $16.54 for the training session, $0.46 for the smoke tests) |
| Alibaba Cloud Model Studio (Bailian) | 397B teacher test generation: 0.74 million input tokens, 0.039 million output tokens, about ¥1.2 |
| DeepSeek | Not used in this round |

## Issues and fixes

| Issue | Impact | Fix |
|---|---|---|
| The shared rclone client ID hit a Google quota limit (`RATE_LIMIT_EXCEEDED`) | The OPD smoke test was about 2.5 hours late, which delayed formal training by about 3 hours. At the end, OPD 1k, 2k, 4k and SFT 1k, 4k each stalled on the bf16 upload, for up to 1 hour | Training no longer waits for Drive; more retries; bf16 upload moved to the background (new version in the repo; both runs still used the old version) |
| **Resume fails silently** | The weight names in the checkpoint (`model.language_model.*`) do not match the model being trained, so the Trainer did not actually load the weights on resume | On resume, weights are now loaded with `from_pretrained`. The loss of an interrupted-then-resumed run differs from an uninterrupted run by less than 0.001, verified in the smoke test. Formal training had no interruption and did not use resume |
| Length limit | The rank 1543 prompt exceeds 2048 tokens and would crash OPD mid-run | Limit raised to 4096 |
| GPU fallback logic | The original code waited about 2 hours before switching to H100 | Changed to a 30-minute timer; an A100 came through in the end, H100 not used |
| `colab exec` hangs when commands are submitted through stdin | Two commands did not run; had they run late, they would have interfered with training | Killed once found; scripts are now run from a file with `-f` |
| Kernel restart blocked by a permission check | The OPD wrap-up could not switch to the new code | Waited for the old processes to time out one by one; about 3 extra A100 hours |

## To do

1. **Test evaluation plan**: DeepSeek pairwise comparison (two tiers); reference systems include the untrained student and the 397B teacher; whether to also include GLM is open.
2. **(Optional) Complete the OPD bf16 copies**: re-convert 1k, 2k, 4k from the fp32 checkpoints on Drive and upload them.
3. **Clean up Drive**: `adgenius_checkpoints/_smoke/` (42.3 GB) left by the smoke tests.
