# data/

Frozen datasets shared in Git. How each one is built is in [docs/data.md](../docs/data.md); the gold labels and the test pairs are covered in [docs/evaluation.md](../docs/evaluation.md). Each dataset's counts, sources and hashes are in a manifest: most directories have their own, while the sources and hashes of `processed/v1/` are in `splits/v1/manifest.json`.

| Path | Contents |
|---|---|
| `splits/v1/` | Frozen source split: `gold.jsonl` (100) and `test.jsonl` (1,000) with source ASINs and line numbers, and the split `manifest.json` |
| `processed/v1/` | The original source records of the 100 gold and 1,000 test products |
| `eval/gold/product_items.jsonl` | 100 gold ProductItems |
| `eval/gold/results_<generator>.jsonl` | Ads from the four calibration generators (`qwen_local`, `gemma_31b`, `glm53_flash`, `longcat`), 100 each, GenerationResult |
| `eval/gold/candidate_pairs.jsonl` | 100 CandidatePairs, one per product, with `candidate_pairs.manifest.json` |
| `eval/gold/pairwise_annotations_zhou.jsonl` | 100 human pairwise labels |
| `eval/gold/rubric_sample.jsonl` | 130 ads sampled for rubric labels, with `rubric_sample.manifest.json` |
| `eval/gold/rubric_annotations_zhou.jsonl` | 130 human `factual_support` labels (`rubric-v0.2`) |
| `eval/gold/manifest.json` | Gold counts, schemas, hashes, generator settings and the frozen generation prompt |
| `eval/test/product_items.jsonl` | 1,000 test ProductItems, with `manifest.json` |
| `eval/test/bt_pairs_test_sft_opd_v1.jsonl` | 16,000 test pairs for the Bradley–Terry design, with their manifest |
| `train/v1/train_products.jsonl` | 8,000 training ProductItems; line order is the rank (nested 1k/2k/4k/8k) |
| `train/v1/dev_products.jsonl` | 200 dev ProductItems |
| `train/v1/split_index.jsonl` | Split, rank, content group and source line of every train/dev product, with `manifest.json` |
| `train/v1/teacher_qwen397b_{train,dev}.jsonl` | Qwen3.5-397B teacher ads, with `teacher_qwen397b.manifest.json` |

Not in Git: the raw Amazon metadata (outside the repository) and the 709,403-product train-pool index (`artifacts/cache/office_products/train_pool.jsonl`).

Offline check of the gold data, labels and calibration statistics:

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```
