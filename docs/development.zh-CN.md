# 开发说明

[English](development.md) | **简体中文**

本文写给要读代码、改代码或接着做实验的人：仓库怎么分目录、什么进 Git、各步骤读写哪里、共享记录格式、怎么在代码里调用模型、测试怎么跑，以及加新东西时要遵守的约定。实验方法本身见[数据](data.zh-CN.md)、[评测](evaluation.zh-CN.md)和[训练](training.zh-CN.md)。

## 1. 目录

```text
src/adgenius/
  shared/llm.py        统一的 LLM 客户端（OpenAI 兼容、Claude Messages、Google generateContent、Ollama）
  shared/product.py    render_product_information：商品资料 → 发给模型和标注台的文本
  eval/pairwise.py     pairwise 评委：调用、解析、日志、续跑
  eval/pairwise_metrics.py  pairwise 一致率等统计
  eval/rubric.py       rubric 评委
  eval/rubric_metrics.py    rubric 一致率、冲突率和精确 bootstrap 区间
  eval/bradley_terry.py     Bradley–Terry 拟合与 bootstrap
scripts/               命令行入口：数据、生成、评委、统计、校验；训练在 sft/、opd/、formal/
tools/                 本地网页标注台（pairwise、rubric）
configs/models.toml    模型别名 → 平台、端点、密钥变量、请求参数
configs/eval/          评委配置（pairwise_*.toml、rubric_*.toml）和 BT 比较设计（bt/）
prompts/eval/          评委 prompt（pairwise/、rubric/）
metadata/schemas/      共享记录格式的 JSON Schema
data/                  冻结的数据集，见 data/README.md
results/               正式的逐条结果、统计和报告，见 results/README.md
docs/                  文档和论文初稿
tests/                 离线测试
```

脚本只负责编排，不重复实现客户端或评委逻辑；共享逻辑放在 `src/adgenius/`。

## 2. 什么进 Git

| 进 Git | 只在本地 |
|---|---|
| `data/` 中冻结的数据集和 manifest | `artifacts/`：完整调用日志、训练池缓存、checkpoint、运行中间文件 |
| `results/` 中的逐条结果、统计、报告 | `.env`（密钥） |
| 代码、配置、prompt、schema、文档、测试 | 原始 Amazon 数据（放在仓库外） |
| | `deprecated/`：退役的数据、原始人工标签和复核记录、旧试跑、旧文档 |

`.gitignore` 忽略整个 `artifacts/` 和 `deprecated/`，以及标注台和评委运行时的锁文件。一些冻结的 manifest 里有指向 `deprecated/` 或 `artifacts/` 的溯源路径，这些路径只在原作者本地存在，是当时的记录，不要改。

## 3. 各步骤读写哪里

| 步骤 | 读 | 写 |
|---|---|---|
| 数据划分 | 仓库外的原始数据 | `data/splits/v1/`、`data/processed/v1/`；训练池写到 `artifacts/cache/office_products/` |
| gold 候选生成 | `data/eval/gold/product_items.jsonl` | `artifacts/generation/<run>/`（结果和调用日志）；修复失败会改写同一目录，改写前把原文件备份到 `<run>_original/` |
| 构建 pair | gold：`data/eval/gold/` 中四份 GenerationResult（`build_candidate_pairs.py`）。test：BT 设计文件及其中列出的生成文件（`build_bt_pairs.py`） | `--output` 指定的新文件；两者都拒绝覆盖冻结的 pair |
| 人工标注 | `data/eval/gold/` | 同目录下的人工标签文件，每次点击即写入 |
| 评委 | 冻结的 pair 或候选、人工标签 | 结果到 `results/<pairwise|rubric>/<judge_run_id>/`，调用日志到 `artifacts/<pairwise|rubric>/<judge_run_id>/` |
| BT 统计 | BT 设计、pair 文件、评委结果 | `results/bt/<设计名>/` |
| 冒烟测试 | — | 只在传 `--output` 时写原始响应，建议放在 `artifacts/smoke/` |
| 离线校验 | `data/`、`results/` | 不写文件；调用日志和原始数据是可选的 |

运行中的输出先写在 `artifacts/`。确认要冻结为共享数据集时，在 `data/` 下写一份带 manifest 的快照，不改原始运行记录。

## 4. 记录格式

所有 schema 都是 JSON Schema Draft 2020-12，在 [metadata/schemas/](../metadata/schemas/)。记录里的 `protocol_version` 指评判规则版本（如 `pairwise-v0.2`、`rubric-v0.2`），与数据结构版本分开。

| Schema | 一条记录是什么 |
|---|---|
| [ProductItem](../metadata/schemas/product_item.schema.json) | 一件商品：`product_id`、`source_id`、`product_info`（原始字段原样保留），见[数据](data.zh-CN.md)第 4 节 |
| [GenerationResult](../metadata/schemas/generation_result.schema.json) v1.1 | 一条生成的广告 |
| [CandidatePair](../metadata/schemas/candidate_pair.schema.json) | 同一商品的两条候选组成的冻结比较对 |
| [PairwiseResult](../metadata/schemas/pairwise_result.schema.json) | 模型评委对一对的 AB、BA 两次判断，或一位人工的一次判断 |
| [RubricResult](../metadata/schemas/rubric_result.schema.json) | 模型评委或一位人工对一条广告的逐项评分 |
| [BTMetrics](../metadata/schemas/bt_metrics.schema.json) | `results/bt/<设计>/metrics.json` |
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

| `status` | `text` | `error` | 含义 |
|---|---|---|---|
| `success` | 完整广告 | `null` | 模型正常结束 |
| `truncated` | 截断的原文 | `output_too_long` | 因输出长度上限停止，但已写出文字 |
| `failed` | `null` | 错误代码 | 没有可用的广告：请求失败、拒绝、空输出，或长度用完时正文为空 |

错误代码：`timeout`、`network_error`、`rate_limit`、`auth_error`、`provider_error`、`empty_output`、`invalid_output`、`output_too_long`。重试和原始响应只在调用日志里，记录只保留最终结果。

不同用途怎么处理 `truncated` 和 `failed`：

- **给系统排名的评测**（test 上的 10 个系统）：`success` 和 `truncated` 照常评，截断数单独报告。pairwise 和 Bradley–Terry 的分母是全部商品，`failed` 按事先定的规则计分（失败的一方判负）。rubric 中 `failed` 的生成没有广告可判，直接跳过并计入 `skipped_failed_generations`，分母是实际判过的广告。每个系统对每件商品只生成一次，不按内容重新生成；只有基础设施故障导致整批缺失才整批重跑。评委调用失败可以重试。
- **gold 比较对、rubric 校准样本和老师训练数据**：只用 `success`。
- `scripts/retry_failed_candidates.py` 只修复 `failed`，不重试 `truncated`。

### CandidatePair

`candidates` 恰好两条，`candidate_id` 不同，来自同一 `product_id`，来源不能是 `failed`：gold 上的比较对只用 `success`，test 上的 BT 比较对（设计文件中 `include_truncated = true`）也接受 `truncated`。`text` 是复制的快照，构建时核对与来源一致。数组顺序不代表 A/B 位置；同一组候选正序和逆序视为同一对。

### PairwiseResult

按 `judge_type` 分两种：

- `model`：`candidate_mapping` 固定 A、B 各是哪个候选；`pairwise_result` 恰好两项，一个 `AB`、一个 `BA`，两次调用相互独立。BA 时选 A 仍指 `candidate_mapping.A`。每次调用有自己的 `trace_id`。
- `human`：记录顶层有 `annotator_id` 和 `annotation_set_id`，没有 `trace_id`；`presentation` 记录标注者实际看到的 A/B，`pairwise_result` 是单个对象。
- 跨文件比较人工和模型时，一律用 `pair_id` 加 `winner_candidate_id`，不能比较字母 A/B：人工每次打开时左右重新随机，模型的 A/B 是 `candidate_mapping` 的固定映射。

每次判断的状态：

| 状态 | `choice` | `winner_candidate_id` | `error` |
|---|---|---|---|
| `success`，选出赢家 | `A` 或 `B` | 对应候选 ID | `null` |
| `success`，平局 | `tie` | `null` | `null` |
| `failed` | `null` | `null` | 错误代码 |

`winner_candidate_id` 由程序根据 `choice` 和映射算出。一次失败的调用保留记录，不能删掉或当成平局。两次判断怎么合并是统计层的事（见[评测](evaluation.zh-CN.md)第 4 节）。

### RubricResult

同样按 `judge_type` 分 `model`（有 `judge_run_id`、`trace_id`）和 `human`（有 `annotator_id`、`annotation_set_id`）。`rubric_result`：

- 成功：`status="success"`，`criteria` 至少一项，每项有 `criterion_id`、布尔 `value`、`reason`（字符串或 `null`），`error` 为 `null`。`value=false` 是有效评分，不是失败。
- 失败：`status="failed"`，`criteria` 为空，`error` 为错误代码。人工无法判断用 `unjudgeable`。
- `criterion_id` 不重复，且必须与协议规定的指标集合一致（`rubric-v0.2` 只有 `factual_support`）。

### 统计文件

`BTMetrics` 和 `RubricGeneratorMetrics` 是单个 JSON 对象，带 `schema_version`（`bt_metrics_v1`、`rubric_generator_metrics_v1`），格式变化时递增。`summarize_bt.py`、`evaluate_rubric.py`、`summarize_rubric.py` 在写文件前按 schema 校验，不合格不写。单次 pairwise 运行的 `metrics.json` 不用 schema。校准阶段的统计文件（`results/pairwise/comparison/` 和 `results/rubric/comparison/` 下的 `metrics.json`）也不用 schema。`validate_gold_data.py` 只核对数据哈希并重算其中的点统计（一致率等），区间和 token 数不重算。rubric 的汇总可以用 `compare_rubric.py` 重建；四评委 pairwise 汇总的 bootstrap 区间和报告是当时离线分析的产物，没有一键重建的脚本。

### 数据集级约束

逐行 schema 检查不了的，在构建数据集时检查：`product_id` 唯一且跨数据集一致；`source_id` 与原始商品对应；pair 两条候选同商品、不同 ID，来自 gold 时都是 `success`，来自 test 时是 `success` 或 `truncated`；rubric 的 `candidate_id` 指向有文字的候选（校准样本只用 `success`）且 `product_id` 一致；人工和模型比较时用同样的候选；输入条件和协议版本不一定相同（pairwise 人工看商品资料、用 `pairwise-v0.1`，模型只看广告、用 `pairwise-v0.2`；rubric 两边都看商品资料、都用 `rubric-v0.2`），评委运行的 manifest 分别记录。数据集的 `manifest.json` 记录 schema 版本和哈希、来源文件哈希和 ID 规则，记录本身不重复这些字段。

## 5. 在代码里调用模型

```python
from dotenv import load_dotenv
from adgenius.shared.llm import LLMClient, ModelConfig

load_dotenv(".env")  # 客户端只从环境变量读密钥
config = ModelConfig.from_toml("configs/models.toml", "deepseek")
with LLMClient(config) as client:
    response = client.generate(
        [{"role": "user", "content": "Write a short product ad."}],
        max_output_tokens=256,
        temperature=0.2,
    )
print(response.text)
```

- 支持 OpenAI 兼容协议、Claude Messages、Google generateContent 和本地 Ollama。
- 可以传 `json_mode` 和原生 `provider_options`；后者直接并入请求 JSON，但不能覆盖模型、消息和 token 上限。`models.toml` 里模型的 `request_options` 放平台设置，例如关闭思考。
- 没有设置密钥变量时，请求在发出前就抛出 `ValueError`。
- 重试次数有上限，最终失败时抛出 `LLMError`（带尝试次数、HTTP 状态码等信息）；客户端不修复模型输出的 JSON，也不隐藏失败。
- 阿里云端点默认北京；用其他工作空间时设置 `DASHSCOPE_BASE_URL`。
- 脚本显式加载 `.env`；不要把密钥写进代码、日志或提交。

## 6. 测试

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

全部离线，不需要 API key。覆盖：客户端（含 Google）、生成和重试、pair 构建、标注台后端、两个评委、BT 和 rubric 统计、train/dev 划分和 test 商品构建、训练辅助脚本（不需要 GPU 或 Colab）、gold 数据校验，以及文档检查（`test_docs.py`：每篇文档的中英文版本都在、切换行正确、两种语言的标题/表格/代码块数量和数字、链接目标一致，中文版链接到有中文版的文档时用中文版，Git 跟踪的 Markdown 文件里的相对链接都能解析）。

pairwise 标注台的前端逻辑另有一个 Node 测试：

```bash
node tests/test_pairwise_annotation_frontend.cjs
```

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

重新核对 gold 数据、人工标签和校准统计，见[数据](data.zh-CN.md)第 9 节。

## 7. 加新东西时

- **新数据集**：放在 `data/` 下自己的目录，带 `manifest.json`（来源、哈希、schema 版本、生成命令）。写入前检查与 gold、test、train、dev 不重叠。冻结后不覆盖。不是每个脚本都会保护冻结文件：`build_candidate_pairs.py`、`build_bt_pairs.py`、`build_test_products.py`、`build_train_split.py` 和 `import_generation_outputs.py` 默认拒绝覆盖；`build_data_split.py`、`build_rubric_sample.py`、`generate_teacher_data.py`（冻结一个集合时）以及 `summarize_bt.py`、`summarize_rubric.py`、`compare_rubric.py` 的默认输出会直接写固定路径，不会询问。只想核对时，给它们指定新的输出路径。
- **新评委运行**：用新的 `judge_run_id`，不要复用已有目录；配置放在 `configs/eval/`，prompt 放在 `prompts/eval/`。正式结果进 `results/`，调用日志留在 `artifacts/`。
- **新 test 比较**：先写好并提交 BT 设计文件，再调用评委。
- **独立的 ID**：数据划分、数据集、标注修订、评委协议和运行各用各的 ID，不要合并。已有的 run ID 和标注集 ID（如 `gold_pairwise_v2`）即使目录名变了也保持不变。
- **新文档**：英文 `X.md` 和中文 `X.zh-CN.md` 同时写，顶部放切换行，两版结构和数字保持一致；`test_docs.py` 会检查。实验报告（`results/` 下）只写英文。
- **提交前**：跑全部测试和 `validate_gold_data.py`。
