# Development notes

**English** | [简体中文](development.zh-CN.md)

This document is for people who want to read or change the code, or continue the experiments: how the repository is organized, what goes into Git, where each step reads and writes, the shared record formats, how to call models from code, how to run the tests, and the conventions to follow when adding something new. The experimental methods themselves are in [Data](data.md), [Evaluation](evaluation.md) and [Training](training.md).

## 1. Layout

```text
src/adgenius/
  shared/llm.py        unified LLM client (OpenAI-compatible, Claude Messages, Google generateContent, Ollama)
  shared/product.py    render_product_information: product information → text sent to models and workbenches
  eval/pairwise.py     pairwise judge: calls, parsing, journal, resume
  eval/pairwise_metrics.py  pairwise agreement and other statistics
  eval/rubric.py       rubric judge
  eval/rubric_metrics.py    rubric agreement, conflict rates and exact bootstrap intervals
  eval/bradley_terry.py     Bradley–Terry fit and bootstrap
scripts/               command-line entry points: data, generation, judges, statistics, validation; training in sft/, opd/, formal/
tools/                 local web workbenches (pairwise, rubric)
configs/models.toml    model alias → provider, endpoint, key variable, request parameters
configs/eval/          judge configs (pairwise_*.toml, rubric_*.toml) and BT comparison designs (bt/)
prompts/eval/          judge prompts (pairwise/, rubric/)
metadata/schemas/      JSON Schemas for the shared record formats
data/                  frozen datasets, see data/README.md
results/               official per-item results, statistics and reports, see results/README.md
docs/                  documents and the paper draft
tests/                 offline tests
```

Scripts only orchestrate; they do not reimplement client or judge logic. Shared logic lives in `src/adgenius/`.

## 2. What goes into Git

| In Git | Local only |
|---|---|
| Frozen datasets and manifests in `data/` | `artifacts/`: full call logs, training pool cache, checkpoints, intermediate run files |
| Per-item results, statistics and reports in `results/` | `.env` (keys) |
| Code, configs, prompts, schemas, documents, tests | Raw Amazon data (kept outside the repository) |
| | `deprecated/`: retired data, raw human labels and review records, old pilots, old documents |

`.gitignore` ignores all of `artifacts/` and `deprecated/`, as well as the lock files of the workbenches and judge runs. Some frozen manifests contain provenance paths that point to `deprecated/` or `artifacts/`. These paths exist only on the original author's machine; they record the state at that time and should not be changed.

## 3. Where each step reads and writes

| Step | Reads | Writes |
|---|---|---|
| Data split | Raw data outside the repository | `data/splits/v1/`, `data/processed/v1/`; the training pool goes to `artifacts/cache/office_products/` |
| Gold candidate generation | `data/eval/gold/product_items.jsonl` | `artifacts/generation/<run>/` (results and call log); repairing failures rewrites the same directory, after backing up the originals to `<run>_original/` |
| Pair building | Gold: the four GenerationResult files in `data/eval/gold/` (`build_candidate_pairs.py`). Test: the BT design and the generation files it lists (`build_bt_pairs.py`) | A new file given by `--output`; both refuse to overwrite frozen pairs |
| Human labeling | `data/eval/gold/` | Human label files in the same directory, written on every click |
| Judges | Frozen pairs or candidates, human labels | Results to `results/<pairwise|rubric>/<judge_run_id>/`, call logs to `artifacts/<pairwise|rubric>/<judge_run_id>/` |
| BT statistics | BT design, pair file, judge results | `results/bt/<design_name>/` |
| Smoke test | — | writes the raw response only when `--output` is given; `artifacts/smoke/` is the suggested place |
| Offline validation | `data/`, `results/` | Writes no files; call logs and raw data are optional |

Outputs of a run are written to `artifacts/` first. Once you decide to freeze them as a shared dataset, write a snapshot with a manifest under `data/` and leave the original run record unchanged.

## 4. Record formats

All schemas are JSON Schema Draft 2020-12 and live in [metadata/schemas/](../metadata/schemas/). The `protocol_version` in a record is the version of the judging rules (for example `pairwise-v0.2`, `rubric-v0.2`), separate from the version of the data structure.

| Schema | What one record is |
|---|---|
| [ProductItem](../metadata/schemas/product_item.schema.json) | One product: `product_id`, `source_id`, `product_info` (raw fields kept as is); see [Data](data.md) Section 4 |
| [GenerationResult](../metadata/schemas/generation_result.schema.json) v1.1 | One generated ad |
| [CandidatePair](../metadata/schemas/candidate_pair.schema.json) | A frozen comparison pair of two candidates for the same product |
| [PairwiseResult](../metadata/schemas/pairwise_result.schema.json) | A model judge's AB and BA judgments of one pair, or one judgment by one human annotator |
| [RubricResult](../metadata/schemas/rubric_result.schema.json) | Per-criterion scores for one ad from a model judge or one human annotator |
| [BTMetrics](../metadata/schemas/bt_metrics.schema.json) | `results/bt/<design>/metrics.json` |
| [RubricGeneratorMetrics](../metadata/schemas/rubric_generator_metrics.schema.json) | `results/rubric/<run>/metrics.json` |

### GenerationResult

```json
{
  "candidate_id": "cand_000001",
  "product_id": "test_product_000000",
  "run_id": "gen_example",
  "sample_index": 0,
  "generation_result": {"status": "success", "text": "A reliable metal stapler for everyday office work.", "error": null},
  "trace_id": "call_000001"
}
```

| `status` | `text` | `error` | Meaning |
|---|---|---|---|
| `success` | Full ad | `null` | The model finished normally |
| `truncated` | Truncated original text | `output_too_long` | Stopped at the output length limit, but text was written |
| `failed` | `null` | Error code | No usable ad: request failure, refusal, empty output, or an empty body when the length limit ran out |

Error codes: `timeout`, `network_error`, `rate_limit`, `auth_error`, `provider_error`, `empty_output`, `invalid_output`, `output_too_long`. Retries and raw responses are only in the call log; the record keeps only the final result.

How different uses handle `truncated` and `failed`:

- **Evaluations that rank systems** (the 10 systems on test): `success` and `truncated` are evaluated as usual, and the number of truncated ads is reported separately. In pairwise and Bradley–Terry the denominator is all products, and `failed` is scored by a rule fixed in advance (the failed side loses). In the rubric a `failed` generation has no ad to judge, so it is skipped and counted in `skipped_failed_generations`; the denominator is the ads judged. Each system generates once per product and is not regenerated based on content; a whole batch is rerun only when an infrastructure failure leaves the whole batch missing. Failed judge calls may be retried.
- **Gold comparison pairs, rubric calibration samples and teacher training data**: only `success` is used.
- `scripts/retry_failed_candidates.py` repairs only `failed` and does not retry `truncated`.

### CandidatePair

`candidates` has exactly two entries with different `candidate_id`s, from the same `product_id`, and neither source may be `failed`: gold pairs use only `success`, and the BT pairs on test (`include_truncated = true` in the design file) also accept `truncated`. `text` is a copied snapshot, checked against its source at build time. The array order does not indicate the A/B position; the same two candidates in forward and reverse order count as the same pair.

### PairwiseResult

There are two kinds, by `judge_type`:

- `model`: `candidate_mapping` fixes which candidate is A and which is B; `pairwise_result` has exactly two entries, one `AB` and one `BA`, from two independent calls. In BA, choosing A still means `candidate_mapping.A`. Each call has its own `trace_id`.
- `human`: the record has top-level `annotator_id` and `annotation_set_id` and no `trace_id`; `presentation` records the A/B the annotator actually saw, and `pairwise_result` is a single object.
- When comparing human and model judgments across files, always use `pair_id` plus `winner_candidate_id`, never the letters A/B: a human's left/right order is reshuffled every time a pair is opened, while a model's A/B is the fixed `candidate_mapping`.

Status of each judgment:

| Status | `choice` | `winner_candidate_id` | `error` |
|---|---|---|---|
| `success`, winner chosen | `A` or `B` | The corresponding candidate ID | `null` |
| `success`, tie | `tie` | `null` | `null` |
| `failed` | `null` | `null` | Error code |

`winner_candidate_id` is computed by the program from `choice` and the mapping. A failed call keeps its record; it must not be deleted or treated as a tie. How the two judgments are combined is a matter for the statistics layer (see [Evaluation](evaluation.md) Section 4).

### RubricResult

Also split by `judge_type` into `model` (with `judge_run_id`, `trace_id`) and `human` (with `annotator_id`, `annotation_set_id`). `rubric_result`:

- Success: `status="success"`, `criteria` has at least one entry, each with `criterion_id`, a boolean `value` and `reason` (string or `null`), and `error` is `null`. `value=false` is a valid score, not a failure.
- Failure: `status="failed"`, `criteria` is empty, and `error` is an error code. A human who cannot judge uses `unjudgeable`.
- `criterion_id`s are unique and must match the set of criteria defined by the protocol (`rubric-v0.2` has only `factual_support`).

### Statistics files

`BTMetrics` and `RubricGeneratorMetrics` are single JSON objects with a `schema_version` (`bt_metrics_v1`, `rubric_generator_metrics_v1`), which is incremented when the format changes. `summarize_bt.py`, `evaluate_rubric.py` and `summarize_rubric.py` validate against the schema before writing and do not write a file that fails. The `metrics.json` of a single pairwise run has no schema. The statistics files from the calibration stage (`metrics.json` in `results/pairwise/comparison/` and `results/rubric/comparison/`) have no schema either. `validate_gold_data.py` only checks the data hashes and recomputes their point statistics (agreement and so on); intervals and token totals are not rechecked. The rubric summary can be rebuilt with `compare_rubric.py`; the bootstrap intervals and report of the four-judge pairwise summary come from an offline analysis at the time and have no one-step rebuild script.

### Dataset-level constraints

What per-line schema checks cannot catch is checked when a dataset is built: `product_id` is unique and consistent across datasets; `source_id` matches the raw product; the two candidates of a pair are for the same product and have different IDs, and are both `success` on gold or `success`/`truncated` on test; a rubric `candidate_id` points to a candidate with text (the calibration sample uses only `success`) with the same `product_id`; human and model comparisons use the same candidates, but the input conditions and protocol versions may differ (in pairwise, the human sees the product information and uses `pairwise-v0.1`, while the model sees only the ads and uses `pairwise-v0.2`; in rubric, both see the product information and use `rubric-v0.2`), and the judge run's manifest records each. A dataset's `manifest.json` records the schema version and hash, the source file hashes and the ID rules; the records themselves do not repeat these fields.

## 5. Calling models from code

```python
from dotenv import load_dotenv
from adgenius.shared.llm import LLMClient, ModelConfig

load_dotenv(".env")  # the client reads keys only from environment variables
config = ModelConfig.from_toml("configs/models.toml", "deepseek")
with LLMClient(config) as client:
    response = client.generate(
        [{"role": "user", "content": "Write a short product ad."}],
        max_output_tokens=256,
        temperature=0.2,
    )
print(response.text)
```

- Supports the OpenAI-compatible protocol, Claude Messages, Google generateContent and local Ollama.
- You can pass `json_mode` and native `provider_options`; the latter is merged directly into the request JSON but cannot override the model, the messages or the token limit. Provider settings, such as turning off thinking, go in the model's `request_options` in `models.toml`.
- If the key variable is not set, the request raises a `ValueError` before anything is sent.
- Retries are capped, and a final failure raises an `LLMError` (with the number of attempts, the HTTP status code and similar details); the client does not repair JSON output by the model and does not hide failures.
- The Alibaba Cloud endpoint defaults to Beijing; set `DASHSCOPE_BASE_URL` to use another workspace.
- Scripts load `.env` explicitly; do not put keys in code, logs or commits.

## 6. Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

All tests are offline and need no API key. They cover: the client (including Google), generation and retries, pair building, the workbench backends, both judges, BT and rubric statistics, the train/dev split and the test-product build, training helper scripts (no GPU or Colab needed), gold data validation, and document checks (`test_docs.py`: every document has both an English and a Chinese version, the switch line is correct, the two languages have the same headings, tables, code block counts and numbers, and the same link targets, a Chinese version links to the Chinese version of any document that has one, and every relative link in the Markdown files tracked by Git resolves).

The frontend logic of the pairwise workbench has a separate Node test:

```bash
node tests/test_pairwise_annotation_frontend.cjs
```

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

This re-checks the gold data, the human labels and the calibration statistics; see [Data](data.md) Section 9.

## 7. When adding something new

- **New dataset**: put it in its own directory under `data/`, with a `manifest.json` (source, hashes, schema version, build command). Before writing, check that it does not overlap with gold, test, train or dev. Once frozen, do not overwrite it. Not every script protects frozen files: `build_candidate_pairs.py`, `build_bt_pairs.py`, `build_test_products.py`, `build_train_split.py` and `import_generation_outputs.py` refuse to overwrite by default, but `build_data_split.py`, `build_rubric_sample.py`, `generate_teacher_data.py` (when it freezes a set) and the default outputs of `summarize_bt.py`, `summarize_rubric.py` and `compare_rubric.py` write to fixed paths without asking. Give them a new output path when you only want to check.
- **New judge run**: use a new `judge_run_id` and do not reuse an existing directory; configs go in `configs/eval/` and prompts in `prompts/eval/`. Official results go into `results/`; call logs stay in `artifacts/`.
- **New test comparison**: write and commit the BT design file before calling the judge.
- **Separate IDs**: data splits, datasets, label revisions, judge protocols and runs each use their own IDs; do not merge them. Existing run IDs and annotation set IDs (such as `gold_pairwise_v2`) stay the same even if directory names change.
- **New documents**: write the English `X.md` and the Chinese `X.zh-CN.md` together, with the switch line at the top, and keep the structure and numbers of the two versions the same; `test_docs.py` checks this. Experiment reports (under `results/`) are written in English only.
- **Before committing**: run all tests and `validate_gold_data.py`.
