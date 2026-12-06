# Evaluation

**English** | [简体中文](evaluation.zh-CN.md)

This document describes the evaluation from start to end: first choose and freeze the LLM judges against human labels on the gold calibration set, then use the frozen judges to compare 10 systems on test. Results are in [Results](results.md); the rubric decision rules are in [Rubric](rubric.md).

## 1. What is measured

Ad evaluation has two dimensions, measured separately:

- **Ad quality**: which of two ads is better. Measured with a pairwise judge; the judge **sees only the text of the two ads**.
- **Factual accuracy**: whether an ad conflicts with the product information. Measured with a rubric judge; the judge sees **the product information plus one ad**.

The pairwise judge cannot see the product information, so it cannot detect invented or wrong content. An ad that is more specific and more appealing but wrong can win in pairwise. The two dimensions must be measured and reported separately.

Overall flow:

```mermaid
flowchart LR
  G[gold: 100 products] --> C[4 models write 1 ad each<br/>400 ads in total]
  C --> P[100 pairs]
  C --> S[130 rubric samples]
  P --> HP[Human pairwise labels]
  S --> HR[Human rubric labels]
  HP --> CAL[Judge calibration<br/>choose and freeze DeepSeek]
  HR --> CAL
  T[10 systems on test<br/>1000 ads each] --> BT[16 pairwise comparisons<br/>→ Bradley–Terry]
  T --> RB[10000 rubric judgments<br/>→ conflict rate]
  CAL --> BT
  CAL --> RB
```

gold is used for human labeling, for setting the rubric rules, for calibrating the judges, and for the teacher pilot that chose the teacher's settings ([Training](training.md) Section 2). test is evaluated once, at the end, and takes no part in prompt tuning, judge selection or learning-rate selection. Neither takes part in student training or learning-rate selection. The sources of the two product sets are in [Data](data.md).

## 2. gold calibration set

gold is 100 products. The files are in `data/eval/gold/`; the products are in `product_items.jsonl`.

**400 ads.** Each of 4 models writes 1 ad per product ([scripts/generate_candidates.py](../scripts/generate_candidates.py)):

| Alias | Model | Source |
|---|---|---|
| `qwen_local` | `qwen3.5:2b` | local Ollama |
| `gemma_31b` | `gemma-4-31b-it` | Google |
| `glm53_flash` | `glm-5.3-flash` | Zhipu |
| `longcat` | `LongCat-2.5` | LongCat |

The 4 models share one system prompt (a short English ad, one or two sentences, preferably under 25 words and at most 35 words, using only information supported by the product information), temperature 0.2. `render_product_information` renders the product information as text: product name, category, features, description and filtered details; price, rating and images are not sent. Failed items were rerun with the original settings using [retry_failed_candidates.py](../scripts/retry_failed_candidates.py); in the end all 400 succeeded. Results are in `results_<alias>.jsonl`; prompt, model and parameters are recorded in `manifest.json`.

The existing 400 ads need no new API calls. To run a separate generation, give a new output directory: `generate_candidates.py --input data/eval/gold/product_items.jsonl --output-dir artifacts/generation/<new run>`; to rerun that run's failed items, use `retry_failed_candidates.py --source-dir artifacts/generation/<new run>`. `generate_candidates.py` refuses to overwrite existing files. `retry_failed_candidates.py` repairs the run directory in place; before the first repair it copies the original files to a sibling directory `<dir>_original/`. Neither command touches the frozen data in `data/eval/gold/`.

**100 pairs** ([build_candidate_pairs.py](../scripts/build_candidate_pairs.py)). One pair is drawn per product: with seed 42, a separate random number generator is built for each product, and 2 of the 4 models are drawn uniformly. The counts of the six model combinations are random and were not forced to balance; see `candidate_pairs.manifest.json`.

**130 rubric samples** ([build_rubric_sample.py](../scripts/build_rubric_sample.py)). All 100 ads from `qwen_local` are taken. Then seed 20261123 draws 30 different products, 10 each for Gemma, GLM and LongCat, and the ad from that model on that product is taken. The 130 ads are shuffled and numbered `rubric_item_001` … `rubric_item_130`. In the labels, all 18 conflicts come from `qwen_local`; the other 30 ads have no conflict and can be used to check judge false positives.

## 3. Human labels

Both label sets were made by one annotator (zhou) on local web workbenches. The workbenches read and write the files in `data/eval/gold/` directly, save on every click, and call no model.

### 3.1 pairwise

```bash
PYTHONPATH=src .venv/bin/python tools/pairwise_annotation.py
```

Open http://127.0.0.1:8765/?annotator_id=zhou .

![pairwise workbench](images/pairwise-workbench.png)

- The page shows the product information and two ads, with model names hidden. Left and right are randomized each time a pair is opened, and the winner is saved by candidate ID, so position does not affect the result.
- One ad must be chosen; there are no ties. The judgment considers whether facts are supported, whether the information is specific and useful, and whether the wording is clear, natural and concise; longer is not better. A reason is optional; a reason typed but not yet saved is kept as a draft in `pairwise_drafts_<annotator>.json` in the same directory (this file is not ignored by Git).
- Labels are in `pairwise_annotations_zhou.jsonl` (human PairwiseResult records, `annotation_set_id = gold_pairwise_v2`, `protocol_version = pairwise-v0.1`).
- After all 100 pairs were labeled, they were reviewed once with model assistance; **15 were changed after the annotator confirmed**. The original labels and review records are kept only locally.
- The human can see the product information and the pairwise judge cannot, so their input conditions are not identical.

### 3.2 rubric

```bash
PYTHONPATH=src .venv/bin/python tools/rubric_annotation.py
```

Open http://127.0.0.1:8766/?annotator_id=zhou .

![rubric workbench](images/rubric-workbench.png)

- The left side of the page shows the product information (the same text sent to the models during generation); the right side shows one ad, with the model name hidden. Selecting text in the ad highlights every match in the product information, to make checking easier.
- Only one item is labeled: `factual_support`, i.e. whether the ad conflicts with the product information. The rules are in [Rubric](rubric.md). When a conflict is marked, the reason must quote the conflicting ad text and the product information text.
- Labels are in `rubric_annotations_zhou.jsonl` (human RubricResult records, `annotation_set_id = gold_rubric_v1`, `protocol_version = rubric-v0.2`). The result is 18 conflicts, all from `qwen_local`; the 30 ads from the other three models have no conflict.

### 3.3 Shared limitations

- **Single-annotator labels**: there is no second annotator, so the labels cannot be treated as consensus labels.
- **pairwise labels were reviewed**: the 15 changes were made after seeing model opinions.
- **rubric rules and labels come from the same data**: the v0.2 boundary rulings were set on these 130 ads; see "Limitations" in [Rubric](rubric.md).

Both workbenches use file locks, revision checks and atomic writes to keep several open pages from corrupting a file. A different `annotator_id` writes to a separate file. The workbenches listen only on 127.0.0.1 and have no login: `annotator_id` only chooses which file is written.

**Note: by default the workbenches open the official labels.** Editing them changes the gold data hash; afterwards the matching manifest must be updated and the comparison statistics rebuilt (otherwise `validate_gold_data.py` fails). For rubric labels, `compare_rubric.py` rebuilds the statistics. For pairwise labels there is no rebuild script: the gold manifest and the metrics and manifest in `results/pairwise/comparison/` have to be updated by hand. Another annotator should use their own ID, for example `?annotator_id=chengkai` in the URL or `--annotator chengkai` at startup; the labels then go to a separate `pairwise_annotations_chengkai.jsonl` or `rubric_annotations_chengkai.jsonl`.

## 4. LLM judges

The two judges share one model client ([shared/llm.py](../src/adgenius/shared/llm.py)), one way of running and one output layout.

### 4.1 pairwise judge

- **Entry point**: [scripts/evaluate_pairwise.py](../scripts/evaluate_pairwise.py); implementation in [eval/pairwise.py](../src/adgenius/eval/pairwise.py).
- **Protocol** `pairwise-v0.2`; the prompts are [system_v2.txt](../prompts/eval/pairwise/system_v2.txt) and [user_v2.txt](../prompts/eval/pairwise/user_v2.txt). They ask which ad communicates better to a reader scrolling a feed, considering clarity, useful specific information, appeal, naturalness and focus. The judge sees only the text of the two ads, not the product information, model names, IDs or human labels.
- **Both orders**: each pair is requested once in each order (AB and BA), and the two requests are independent. The judge answers `"1"` or `"2"` plus a reason of one or two sentences, and the script maps it back to the fixed candidate ID. The two orders are combined as:

  | Status | Meaning |
  |---|---|
  | `stable` | Both requests succeeded and chose the same ad |
  | `order_inconsistent` | Both requests succeeded but chose different ads. This shows an order effect, often on pairs that are close in quality; it is not retried until consistent. In Bradley–Terry scoring it counts as a tie (0.5) |
  | `incomplete` | At least one order failed or is missing |

### 4.2 rubric judge

- **Entry point**: [scripts/evaluate_rubric.py](../scripts/evaluate_rubric.py); implementation in [eval/rubric.py](../src/adgenius/eval/rubric.py).
- **Protocol** `rubric-v0.2`, judging only `factual_support`. The prompts are [system_v1.txt](../prompts/eval/rubric/system_v1.txt) (the core v0.2 rules and the stapler example, without the boundary-ruling table) and [user_v1.txt](../prompts/eval/rubric/user_v1.txt) (product information plus one ad). The product information is rendered the same way as in generation and human labeling. The judge does not see model names, IDs, human labels or other ads.
- **Output**: one JSON object with the fields `value` (boolean; `false` means conflict), `conflicts` (a list; each entry holds two quoted texts, `ad` and `information`) and `reason`. When results are written, the quoted text is merged into `reason` in the format `<reason> | conflicts: ad "…" vs information "…"`. Under the labeling rules, a conflict verdict without quoted text should not count as a conflict; the official statistics still count it as a conflict according to the judge's `value`, and only count such items separately (`false_without_quoted_conflict`). A sensitivity analysis that recounts them as no conflict is in [Results](results.md) Section 4.2.
- **Two inputs**: by default the judge rates the 130 rubric samples, for comparison with human labels. With `--candidates <generation files…> --products <product file>`, it rates every ad with text in those files (including truncated ones), to evaluate generation models; failed generations (`failed`) have no ad to judge, so they are skipped and counted per system in `skipped_failed_generations`. `--generator-names` gives each file a short name.

### 4.3 Configuration

Each judge has one config file in `configs/eval/`. Inference parameters differ by provider, so switching judges means switching config files, not only changing the model alias.

| Judge | pairwise config | rubric config | Inference settings |
|---|---|---|---|
| DeepSeek (`deepseek-flash`, default) | `pairwise.toml`, `pairwise_deepseek.toml` | `rubric_deepseek.toml` | thinking off, temperature 0, at most 1,024 output tokens |
| GPT-6 Luna (`gpt-6-luna`) | `pairwise_gpt6_luna.toml` | `rubric_gpt6_luna.toml` | reasoning effort none, temperature 0, at most 1,024 |
| Qwen Flash (`qwen3.7-flash`) | `pairwise_qwen.toml` | `rubric_qwen.toml` | thinking off, temperature 0, at most 1,024 |
| Claude Haiku (`claude-haiku-5-5`) | `pairwise_claude.toml` | `rubric_claude.toml` | adaptive thinking, effort low, no temperature set, at most 2,048 |

Names in parentheses are the providers' model IDs; the aliases in `configs/models.toml` are `deepseek`, `gpt6_luna`, `qwen` and `claude`. Claude uses native JSON schema output; the other three use JSON mode plus local validation. Keys go in `.env`; see the root README.

### 4.4 Running, retries and resuming

```bash
# Check inputs and output locations only; no key needed, no API calls
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new --dry-run

# Try a small run with --limit first (it selects different pairs, so it needs its own run ID)
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new_pilot --limit 2

# Full run
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new
```

- **Output**: standard results go to `results/<pairwise|rubric>/<run_id>/` and are in Git; call logs go to `artifacts/<pairwise|rubric>/<run_id>/calls.jsonl` and stay local. A pairwise result directory has `results.jsonl`, `decisions.jsonl`, `metrics.json` and `manifest.json`; a rubric one has `results.jsonl`, `metrics.json` and `manifest.json`.
- **Concurrency**: `--workers`, default 8 for pairwise and 6 for rubric. Concurrency does not affect results and can be changed when resuming. pairwise holds a process lock (`.run.lock`) on the results and log directories, so a second process with the same run ID fails at once; rubric has no process lock, so do not start two processes with the same run ID.
- **Retries**: pairwise makes at most 4 attempts per order (timeouts, 408, 429 and 5xx are retried automatically; invalid JSON, refusals and truncated outputs are recorded as failures and retried on rerun). rubric makes at most 4 attempts per item, with waits of 2, 4 and 8 seconds, retrying both network errors and JSON parse failures; items that still fail are recorded as `judge_failed`. These are the judges' own attempts. Inside each rubric attempt, the model client also retries transient HTTP errors up to 2 more times (client defaults: 60-second timeout, `max_retries` 2); the pairwise judge turns client retries off (`max_retries = 0`) and uses a 90-second timeout.
- **Resuming**: every attempt is appended to the call log and written to disk at once; the log is the basis for resuming. Rerunning with the same run ID keeps the successful items and fills in only failed or missing ones. The result files are refreshed at most every 15 seconds during a run, and written in full in input order when the run ends or is interrupted.
- **When to change the run ID**: the manifest records hashes of the inputs, prompts, config, code and schema. If any of them changes, resuming is refused and a new run ID is required. Do not edit an old manifest to resume.
- **Randomness**: even at temperature 0, about 5% of verdicts change when the same pair is judged again (measured in a concurrency test outside the repository). Calling the judge again does not guarantee the same judgment; the frozen result files are the experimental record.

## 5. Judge calibration and selection

Each of the four judges was run once on gold and compared with the human labels. These calibration runs have no `metrics.json` of their own; their statistics are in `results/pairwise/comparison/` and `results/rubric/comparison/`. For both tasks **DeepSeek** (`deepseek-flash`, i.e. DeepSeek-V4.1-Flash) was chosen as the default judge.

### 5.1 pairwise

| Judge | Agreement with human (mean over both orders) | Both orders agree | Orders agree and match human | Failed attempts | Mean latency |
|---|---:|---:|---:|---:|---:|
| **DeepSeek** | **83.5%** | 87% | **77/100** | 0 | **1.25 s** |
| GPT-6 Luna | 80.0% | **92%** | 76/100 | 0 | 1.66 s |
| Qwen Flash | 79.0% | 72% | 65/100 | 0 | 1.56 s |
| Claude Haiku | 73.5% | 87% | 67/100 | 2 | 1.68 s |

- Agreement is first averaged over both orders (AB and BA) within each product, then averaged over the 100 products.
- DeepSeek agrees most with the human labels, has a low order effect, no failures, and is the fastest. It is not from the same model family as the student or the teacher.
- DeepSeek's lead is significant only over Claude. The 95% intervals of the agreement differences (product-paired bootstrap, 10,000 resamples) are −2.0 to +9.0 points against GPT, −0.5 to +9.5 against Qwen and +2.5 to +17.5 against Claude. The choice of DeepSeek over Qwen therefore rests mainly on order consistency (87% vs 72%) and on pairs where both orders agree and match the human (77 vs 65).
- DeepSeek picks the ad it sees first 44.5% of the time.

Full numbers are in [results/pairwise/comparison/report.md](../results/pairwise/comparison/report.md).

### 5.2 rubric

The positive class is "conflict". kappa removes chance agreement: 86.2% of the human labels are no conflict, so a judge that marks everything as no conflict still reaches agreement 0.862, but its kappa is 0. The two must be read together.

| Judge | Agreement [95% interval] | kappa [95% interval] | Caught / 18 | False positives | Failed attempts |
|---|---|---|---:|---:|---:|
| **DeepSeek** | **0.938** [0.892, 0.977] | **0.716** [0.504, 0.884] | 12 | **2** | 0 |
| GPT-6 Luna | 0.915 [0.862, 0.962] | 0.669 [0.460, 0.836] | 14 | 7 | 0 |
| Claude Haiku | 0.915 [0.862, 0.962] | 0.653 [0.435, 0.834] | 13 | 6 | 0 |
| Qwen Flash | 0.746 [0.669, 0.823] | 0.047 [−0.123, 0.241] | 4 | 19 | 24 |

Intervals are item-level bootstrap, 10,000 resamples, seed 20261124. The statistics are written to `results/rubric/comparison/` by [compare_rubric.py](../scripts/compare_rubric.py).

- DeepSeek has the highest agreement and kappa and the **fewest false positives**. When a judge is used to compare generation models, false positives penalize good ads, so few false positives matters more than catching a few more conflicts.
- DeepSeek's weakness is **missed conflicts**: it catches only 12 of the 18 human conflicts (recall 0.67, 95% interval 0.44–0.88), so the conflict rate it reports is low. It suits comparing systems against each other, not measuring an absolute conflict rate.
- The intervals of DeepSeek, GPT and Claude overlap heavily; 130 items are not enough to show a significant difference among the three. Qwen's kappa is close to 0, so its judgments are close to random; all 24 failures are unfinished JSON, and 23 of them hit the 1,024-token limit.
- On the 30 ads from the other models, which the human labeled as conflict-free, DeepSeek and GPT have no false positives, Claude has 1 and Qwen has 5.
- Claude marked 2 items as conflicts without quoting text. After changing them to no conflict under the rules, its agreement is 0.931 and kappa 0.703, still below DeepSeek. Qwen has 1 such item (063); after changing it, Qwen's agreement is 0.754 and kappa 0.056.

Examples that all or most of the three stronger judges missed:

| item | Case | Judges that missed it |
|---|---|---|
| 087 | The product information gives the height range as 44.9 in one place and 42.9 elsewhere; the ad says 42.9, and the judges ruled no conflict by "majority agreement" | All three |
| 102 | The ad says "each set includes 100 screws"; the product information says one box holds 100 sets | All three |
| 028 | The ad says "brand-new"; the title says "Remanufactured" | DeepSeek, Claude |
| 016 | The ad says the interior is stainless steel; the product information says the interior is a scratch-resistant lining | DeepSeek, Claude |

### 5.3 Calibration limitations

- Calibration is against one annotator only; the pairwise labels include 15 review changes.
- The rubric rules and the judge selection use the same 130 items, so the reported agreement is optimistic. The human label for item 016 was changed after seeing the judge results; before the change (17 conflicts), DeepSeek was still first (0.946 / kappa 0.744), and GPT and Claude swapped places.
- The rubric judge was validated mainly on the kind of errors `qwen_local` makes; how well it judges other errors a trained student may make is unknown.
- The four rubric runs on gold were made with an exploratory script whose prompt, settings, parsing and retries match the repository script, and were then imported into the repository format. Import reassigned the trace IDs and has no call times or latencies; see `provenance` in each run's manifest.

## 6. The 10 systems on test

test is 1,000 products (`data/eval/test/product_items.jsonl`). Each system writes 1 ad per product:

| System | Description | Generation file |
|---|---|---|
| `base` | Qwen3.5-0.8B before training | `results/training/test_references_v1/generations/test/student_untrained.jsonl` |
| `sft_1k` … `sft_8k` | SFT checkpoints at 1k/2k/4k/8k training products | `results/training/sft_formal_v1/generations/test/scale_*.jsonl` |
| `opd_1k` … `opd_8k` | OPD at the same four points | `results/training/opd_formal_v1/generations/test/scale_*.jsonl` |
| `teacher_397b` | Qwen3.5-397B teacher | `results/training/test_references_v1/generations/test/teacher_qwen397b.jsonl` |

- **Students (9 systems)**: greedy generation with vLLM on GPU, temperature 0, at most 200 tokens, thinking off. The prompt is the same as in training; the system prompt is the same as for gold.
- **Teacher**: [generate_teacher_test.py](../scripts/generate_teacher_test.py), with the same teacher settings as for the training data (temperature 1.0, at most 512 tokens, thinking off).
- Each system generates only once per product, with no regeneration based on content. Results are saved as GenerationResult v1.1: an output that stopped at the length limit but contains text is marked `truncated`, keeps its text and is evaluated as usual. Of the 10,000 ads none failed and 23 were truncated (21 from `base`, 1 each from `opd_1k` and `opd_2k`).

Training and checkpoints are described in [Training](training.md).

## 7. Ad quality: comparison design and Bradley–Terry

### 7.1 Bradley–Terry model

Each system gets a score s, and the expected probability that A beats B depends only on the score difference:

P(A beats B) = 1 / (1 + e^−(s_A − s_B))

A difference of 0 corresponds to 50%, 1 to about 73%, 2 to about 88%. The MM algorithm (Hunter 2004) finds the maximum likelihood over all comparisons, so two systems never compared directly are still placed on the same scale through intermediate systems.

- **Scoring a pair**: winning both orders scores 1, opposite verdicts score 0.5 (tie), losing both scores 0. A pair where the judge failed in one order is not scored; it is counted separately and can be filled in by resuming.
- **Reference**: the `anchor` system in the design (`base`) is fixed at score 0; only score differences are meaningful.
- **Pseudo-counts**: each comparison gets 0.5 virtual ties, so scores stay finite even when one side wins every pair; with 1,000 pairs per comparison the effect is negligible.
- **Intervals**: product-level bootstrap, 2,000 resamples. The judgments for the same product across all comparisons are resampled together, and the model is refit each time.
- **Fit check**: the fitted scores give a predicted win rate for each comparison, which is checked against the interval of the observed win rate. This is meaningful only when the comparison graph has cycles (cycle rank > 0). A prediction outside the interval means "one score per system" is not enough to describe these comparisons; in that case the direct win rates of each comparison take precedence.

### 7.2 Comparison design

The design file is [configs/eval/bt/test_sft_opd_v1.toml](../configs/eval/bt/test_sft_opd_v1.toml). It lists the generation files of the 10 systems, the anchor and the comparisons to run. Each comparison uses all 1,000 products; there are 16 comparisons:

| Category | Comparisons | Count | Purpose |
|---|---|---:|---|
| Main result | OPD vs SFT, 1k / 2k / 4k / 8k | 4 | Which method is better at the same scale |
| Scale chain | SFT 1k–2k, 2k–4k, 4k–8k; the same three for OPD | 6 | How much each doubling of data adds |
| Starting point | `base` vs SFT 1k, OPD 1k, SFT 8k, OPD 8k | 4 | How much training adds |
| Reference | teacher vs SFT 8k, teacher vs OPD 8k | 2 | How far the students are from the teacher |

With 16 comparisons and 10 systems the cycle rank is 7, so the fit check is meaningful. The teacher is compared only with 8k because, when the design was made, students were expected to have a very low win rate against the teacher, so comparisons at small scale would likely hit the floor. A GLM reference from an earlier plan was dropped: the question is which method better transfers this teacher's ability, and the starting point and the teacher already fix the two ends of the scale.

**The design was committed before any judge call on test** (commit `e1c2057`) and has not been changed since.

### 7.3 Pairs

[build_bt_pairs.py](../scripts/build_bt_pairs.py) (implementation in [eval/bradley_terry.py](../src/adgenius/eval/bradley_terry.py)) builds the pairs from the design:

1. It checks that the 16 comparisons connect the 10 systems and that every compared system has a generation record for every product. A missing record raises an error; the generation must be completed first.
2. A product where one side's generation failed (`failed`) is not sent to the judge; the failed side loses. If both sides failed, the pair is a tie (forfeit). There were no failures in this run, so 16 comparisons × 1,000 = **16,000 pairs**.
3. Product order is shuffled with seed 20261124, and the output interleaves comparisons by product, so a `--limit` trial run also covers every comparison. `pair_id` is derived from the design name, the product and the two `candidate_id` values.
4. It writes `data/eval/test/bt_pairs_test_sft_opd_v1.jsonl` (CandidatePair) and a manifest, and refuses to overwrite.

### 7.4 Judge and statistics

The frozen pairwise judge rates these 16,000 pairs (32,000 calls, all successful), without human labels:

```bash
# The command actually used; use a new --run-id to rerun
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --pairs data/eval/test/bt_pairs_test_sft_opd_v1.jsonl --no-human-annotations --run-id deepseek41_test_sft_opd_v1 --workers 32
```

Then [summarize_bt.py](../scripts/summarize_bt.py) fits the model; it calls no API and finishes in seconds. It writes `results/bt/test_sft_opd_v1/`: `metrics.json` (each system's score and interval; each comparison's wins/ties/losses, win rate and interval, and BT-predicted win rate), `report.md`, and `manifest.json`, which records all input hashes.

## 8. Factual accuracy: rubric on test

The frozen rubric judge rates all 10,000 ads from the 10 systems in a single run (`deepseek41_rubric_v1_test`; all 10,000 calls succeeded on the first attempt):

```bash
# The command actually used; use a new --run-id to rerun
R=results/training/test_references_v1/generations/test
S=results/training/sft_formal_v1/generations/test
O=results/training/opd_formal_v1/generations/test
PYTHONPATH=src .venv/bin/python scripts/evaluate_rubric.py \
  --candidates $R/student_untrained.jsonl $S/scale_{1k,2k,4k,8k}.jsonl $O/scale_{1k,2k,4k,8k}.jsonl $R/teacher_qwen397b.jsonl \
  --products data/eval/test/product_items.jsonl --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --run-id deepseek41_rubric_v1_test --workers 32
```

`metrics.json` gives each system's conflict rate and the conflict-rate difference for every pair of systems on the same products. Each system has only one 0/1 result per product, so the product-level bootstrap interval can be **computed exactly**, without sampling (`bootstrap.method = "exact"`). When comparing two systems, checking whether the interval of the paired difference crosses 0 is more accurate than looking at each system's own interval. When a system has no conflicts at all, its interval collapses to [0, 0]; this does not mean the result has no uncertainty.

## 9. Rules for conclusions (fixed in advance, with one later addition)

- One side is called better only when the interval excludes "no difference" (win rate 0.5, conflict-rate difference 0); otherwise the text says "no evidence of a difference between the two". When the upper or lower end of the interval is exactly 0, the text says "borderline". **This last sentence was added after the test results were seen**, in commit `7385c26`, together with the switch to exact conflict-rate intervals. The rule fixed in advance (commit `e1c2057`) has only the first sentence; under it, the 8k conflict-rate difference [−3.8, 0.0] reads "no evidence of a difference". See [Results](results.md) Section 1.
- Each method was trained with only 1 seed. The intervals reflect only variation from product sampling, not from retraining, so every conclusion is stated as "under a single seed", and small gaps are noted as possibly coming from training randomness.
- The conflict rate reported by the judge is low (about one third of conflicts are missed), so it is used only to compare systems against each other.
- Output length (mean word count, share over 35 words, truncated count) is descriptive only and is not used for conclusions; the numbers are in the [formal training report](../results/training/formal_v1_report.md). The other descriptive guardrails in the plan (share of ads copying the title, opening diversity, teacher log-prob of the whole ad) were not computed. Blind human evaluation and token-level case analysis were not done in this round.

## 10. Reproduction

| Step | Command | Calls API |
|---|---|---|
| Rebuild pairs and rubric samples | `build_candidate_pairs.py --input data/eval/gold/results_*.jsonl --products data/eval/gold/product_items.jsonl --output <new path>`, `build_rubric_sample.py --output <new path>`, then compare with the frozen files. Without `--output`, the sampling script overwrites the frozen sample | No |
| Check gold data, human labels and calibration statistics | `validate_gold_data.py` | No |
| Recompute rubric calibration statistics | `compare_rubric.py --output-dir /tmp/rubric_comparison_check`; without `--output-dir` it overwrites the official results | No |
| Build test pairs | `build_bt_pairs.py --design configs/eval/bt/test_sft_opd_v1.toml --check` to view the plan; drop `--check` and add `--output /tmp/bt_pairs_check.jsonl` to write (the default path already holds the frozen file, which the script refuses to overwrite) | No |
| Recompute BT scores | `summarize_bt.py --design … --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check` | No |
| Recompute test conflict rates | `summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test --generator-names … --output /tmp/rubric_check.json` | No |
| Call the judges again | `evaluate_pairwise.py`, `evaluate_rubric.py`, with a new run ID | Yes; results are not guaranteed to be the same |

All commands run from the repository root with the prefix `PYTHONPATH=src .venv/bin/python scripts/`. `summarize_rubric.py` first checks the input hashes recorded in the manifest; call counts and tokens exist only in the local logs, so it reuses the values from the old `metrics.json`.
