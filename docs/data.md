# Data

**English** | [简体中文](data.zh-CN.md)

This document describes where the product data comes from, how it is split into non-overlapping sets, how each set is built, and how the IDs link together. The files in each directory are listed in [data/README.md](../data/README.md); the `manifest.json` in each directory is authoritative for exact counts, parameters and hashes. The ads, pairs and human labels on the gold calibration set belong to evaluation; see [Evaluation](evaluation.md), Sections 2–3.

## 1. Source

The product information comes from the Office Products metadata of Amazon Reviews 2023 (Hou et al., 2024): 710,503 products. Only product metadata is used (title, categories, features, description, detailed specifications, etc.), not user reviews. The raw file `meta_Office_Products.jsonl.gz` is not in Git; it is kept outside the repository, and the split manifest records its SHA-256. This data belongs to a third party and is not covered by this project's license; see [LICENSE-DATA.md](../LICENSE-DATA.md).

## 2. The four sets

| Set | Size | Use | Location |
|---|---:|---|---|
| gold | 100 | Human labels, rubric rules, judge calibration and the teacher pilot | `data/eval/gold/` |
| test | 1,000 | Final evaluation only, run once | `data/eval/test/` |
| train | 8,000 | Training; the first 1k/2k/4k/8k rows are four nested data scales | `data/train/v1/` |
| dev | 200 | Learning-rate selection | `data/train/v1/` |

The four sets do not overlap. gold is used for human labeling, for setting the rubric rules, for choosing the judge, and for the teacher pilot that chose the teacher's settings ([Training](training.md) Section 2). test is evaluated once at the end and takes no part in prompt tuning, judge selection or learning-rate selection. Neither gold nor test is used for student training or learning-rate selection.

```mermaid
flowchart LR
  R[Raw metadata<br/>710503 products] --> S[Group by content<br/>fixed split]
  S --> G[gold 100]
  S --> T[test 1000]
  S --> P[Train pool 709403]
  P --> F[Deduplicate, filter]
  F --> D[dev 200]
  F --> TR[train 8000]
  TR --> TA[397B teacher ads]
  D --> TA
```

## 3. Step 1: fixed split

Entry point: [scripts/build_data_split.py](../scripts/build_data_split.py). Outputs: `data/splits/v1/`, `data/processed/v1/` and the local train pool.

1. Read the raw file. `parent_asin` must be non-empty and unique.
2. Group by content: hash the canonical JSON of `main_category`, `title`, `average_rating`, `rating_number`, `features`, `description`, `price`, `store`, `categories` and `details`. Products with identical values in all these fields form one content group and are never assigned to different sets.
3. Sort the content groups deterministically with seed 20261028. Take 100 gold products first, then 1,000 test products; the rest go to the train pool (709,403 products).
4. Write the gold and test membership indexes (`gold.jsonl`, `test.jsonl`, with the ASIN and the 1-based line number in the raw file) and the raw product objects of both sets (`data/processed/v1/`). The train pool index is about 208 MB and exists only locally, at `artifacts/cache/office_products/train_pool.jsonl`.

This guarantees that exact duplicates in these fields never cross sets. It is **not** semantic deduplication, and it does not separate products of the same brand or product family. The raw data has no reliable product-family field. The grouping fields are also not the same as the fields sent to the model (Section 4): two products that differ only in, say, price or rating fall into different groups but would show the model the same text. A check of the rendered text found no such duplicates across sets.

The split script writes to fixed paths and has no overwrite protection. To check a rebuild, pass a new empty directory with `--repo-root` and compare the output with the frozen files. The frozen split manifest has a `cache_provenance` block that was added by hand, so the rebuilt manifest will differ there.

## 4. Product format: ProductItem

Products in all sets are stored as ProductItem ([schema](../metadata/schemas/product_item.schema.json)), one per line, with exactly three fields:

| Field | Meaning |
|---|---|
| `product_id` | Project ID, starting from `gold_product_000000`, `test_product_000000`, `train_product_000000` |
| `source_id` | The raw `parent_asin` |
| `product_info` | All fields of the raw record except `parent_asin`, kept as is: no cleaning, no filling in |

gold and test are numbered from 0 in the line order of `data/processed/v1/`. train and dev keep the IDs from the train-pool index (assigned in raw-file order), so neither file is numbered consecutively from 0 and dev has no prefix of its own; for example, the first line of dev is `train_product_196397`.

**What is stored and what is sent to a model are different.** The product information seen by generation, human labeling and the rubric judge is rendered to text by one function, [`render_product_information`](../src/adgenius/shared/product.py): product name, categories, features, description and filtered details. Price, ratings, images, videos, store, `main_category` and `bought_together` are not sent. Details keys for manufacturer, model number, part number, rank, date first available, discontinued status (these 6 keys) are not sent either.

## 5. Test set

Entry point: [scripts/build_test_products.py](../scripts/build_test_products.py). Outputs: `data/eval/test/product_items.jsonl` (1,000 products) and `manifest.json`.

- The script checks that the input file hash and line order match the split manifest. It then checks the ProductItem format, unique IDs, unchanged values, and that no ASIN or content group is shared with gold, train or dev.
- test is a fixed set and is **not filtered**. 182 of its products have neither features nor description. The training filter removes such products, so test and the training data differ in this respect.
- The script refuses to overwrite existing output. `--force` rebuilds it in place: the product file comes out byte for byte identical, but the manifest records the current commit (`code.git_commit`) and so changes. To check a rebuild without touching the frozen files, copy `data/processed/v1/`, `data/splits/v1/`, `data/train/v1/` and `metadata/schemas/` into a new directory and pass it with `--root`.

## 6. Training and dev sets

Entry point: [scripts/build_train_split.py](../scripts/build_train_split.py). Output: `data/train/v1/`.

1. Read the local train-pool index, and take the product data from the raw gzip file outside the repository (`--source`). Keep only the product with the smallest ID in each content group, then sort by `sha256("20261123:" + group_id)`.
2. Check products in this order and drop those that have no title, have empty features and description, or whose rendered product information exceeds 6,000 characters. 10,127 products were checked: 1,917 had empty features and description, 10 were too long, and none lacked a title.
3. The first 200 eligible products form dev and the next 8,000 form train. **The line order of train is the rank**: the first 1k, 2k, 4k and 8k rows are nested data scales, each containing the previous one.
4. Write the two ProductItem files, `split_index.jsonl` (set, rank, content group and raw line number of each product) and the manifest, then check again: counts, hashes, no shared product, ASIN or content group between dev and train, no overlap with gold/test, and contiguous ranks.

The script refuses to overwrite existing output. `--force` rebuilds it in place: the data files come out byte for byte identical, but the manifest records the current commit (`code.git_commit`) and so changes. To check a rebuild, write to a new directory with `--output-dir`. If the train pool was rebuilt with `build_data_split.py --repo-root <new directory>`, point to it with `--train-pool <new directory>/artifacts/cache/office_products/train_pool.jsonl`.

## 7. Teacher ads

Entry point: [scripts/generate_teacher_data.py](../scripts/generate_teacher_data.py). Outputs: `data/train/v1/teacher_qwen397b_{train,dev}.jsonl` and `teacher_qwen397b.manifest.json`.

- The teacher is Qwen3.5-397B-A17B (`qwen397b` in `configs/models.toml`, Alibaba Cloud Model Studio), with thinking off, temperature 1.0, top_p 1.0, at most 512 output tokens and 1 ad per product. The system prompt is the same as the frozen gold generation prompt; its hash is checked at startup.
- The 8,000 train ads are the SFT targets; the 200 dev ads are kept only as a reference (no loss was computed on them). OPD does not use these ads; it asks the teacher for scores online (see [Training](training.md)).
- Every attempt is written locally to `artifacts/generation/train_v1/<set>/`, and a rerun after an interruption skips products that already succeeded. Only after all products in a set succeed is the set frozen to `data/train/v1/` in product order, with every record validated against the GenerationResult schema.

**Do not run the full command as is.** By default it calls the paid 397B API and, when a set finishes, overwrites the frozen `data/train/v1/teacher_qwen397b_*` files and their manifest without asking. A smoke test with the mock model writes nothing under `data/`:

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_teacher_data.py --model mock --limit 5 --run-dir /tmp/teacher_smoke
```

A new full run should write elsewhere. `--data-dir` is both where the products are read and where the ads are frozen, so first copy `train_products.jsonl` and `dev_products.jsonl` into a new directory, then run `generate_teacher_data.py --workers 8 --data-dir <new directory> --run-dir <another new directory>`; rerun the same command to resume.

## 8. How the IDs link

| ID | Identifies |
|---|---|
| `source_id` | The raw ASIN; kept in both ProductItem and the train pool index |
| `product_id` | Project product ID. Note: the gold/test indexes in `data/splits/v1/` store the raw ASIN, so join them on the ProductItem `source_id`, not on `product_id` |
| `candidate_id` | One generated ad, derived from the generation `run_id`, the `product_id` and the sample index |
| `run_id` | One generation run; model, prompt and parameters are in its manifest |
| `pair_id` | One fixed pair of candidate ads |
| `item_id` | The display ID `rubric_item_NNN` in the rubric sample, used only within the sample; rubric labels are joined on `candidate_id` |
| `judge_run_id` | One judge run, matching one directory under `results/` |
| `trace_id` | One API call, used to find the raw request and response in the local call logs |
| System name | Short name in the test evaluation (`base`, `sft_1k` … `teacher_397b`), mapped to generation files in the BT design file |

A typical trace back: judge result → `pair_id` → two `candidate_id`s → generation file and `product_id` → ProductItem `source_id` → raw product and line number.

## 9. What can be rebuilt

| Step | Rebuildable | Requirements |
|---|---|---|
| Raw data → split and train pool | Yes, deterministic | Raw file with matching hash, seed 20261028; write to a new directory |
| Raw products → gold ProductItem | Not by script | There is no separate conversion script; the rules are in Section 4; use the frozen files |
| Raw products → test ProductItem | Yes, byte for byte (the manifest's commit field changes) | `build_test_products.py --root <copy>` (Section 5) |
| Train pool → train and dev | Yes, byte for byte (the manifest's commit field changes) | Local train-pool index and the raw gzip file; `build_train_split.py --output-dir <new directory>` |
| Products → teacher ads | Not verbatim | External model, temperature 1.0; the frozen files are authoritative |

Whether the evaluation data (ads, pairs, labels, judge results) can be rebuilt is covered in [Evaluation](evaluation.md), Section 10.

Data checks that make no API calls:

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

It checks the hashes and schemas of the gold files, the identity and coverage of the 400 ads, the pair sampling and the human-label mapping, whether redrawing the rubric sample with its seed gives the same sample, and recomputes the judge calibration statistics. It does not check the test evaluation and does not audit the full raw data or the train pool.

## 10. Local-only files

| Path | Contents |
|---|---|
| Outside the repository: `../data/raw/amazon_reviews_2023/meta_categories/meta_Office_Products.jsonl.gz` | Raw metadata |
| `artifacts/cache/office_products/train_pool.jsonl` | Train pool index of 709,403 products, about 208 MB |
| `artifacts/generation/<run>/` | Snapshots and full call logs of generation runs, including failures and retries |
| `deprecated/` | Retired data, raw human labels and review records, older docs; not in Git |

Several frozen manifests contain provenance paths into `deprecated/`, which exist only locally.
