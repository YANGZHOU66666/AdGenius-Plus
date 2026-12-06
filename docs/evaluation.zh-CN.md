# 评测

[English](evaluation.md) | **简体中文**

本文讲评测这条线从头到尾怎么做：先在 gold 校准集上用人工标签选定并冻结 LLM 评委，再用冻结的评委在 test 上比较 10 个系统。结果见[结果](results.zh-CN.md)，rubric 的判定规则见 [Rubric](rubric.zh-CN.md)。

## 1. 测什么

广告评测分两个维度，分开测：

- **广告质量**：两条广告哪条更好。用 pairwise 评委，评委**只看两条广告的文字**。
- **事实准确性**：广告有没有和商品资料冲突。用 rubric 评委，评委看**商品资料加一条广告**。

pairwise 评委看不到商品资料，所以发现不了编造或说错的内容；一条写得更具体、更吸引人但说错了的广告，可能在 pairwise 中获胜。两个维度必须分开测、分开报告。

整体流程：

```mermaid
flowchart LR
  G[gold：100 件商品] --> C[4 个模型各写 1 条<br/>共 400 条广告]
  C --> P[100 个 pair]
  C --> S[130 条 rubric 样本]
  P --> HP[人工 pairwise 标签]
  S --> HR[人工 rubric 标签]
  HP --> CAL[评委校准<br/>选定并冻结 DeepSeek]
  HR --> CAL
  T[test 上 10 个系统<br/>各 1000 条广告] --> BT[16 组 pairwise 对比<br/>→ Bradley–Terry]
  T --> RB[10000 条 rubric 判断<br/>→ 冲突率]
  CAL --> BT
  CAL --> RB
```

gold 用于人工标注、制定 rubric 规则、校准评委，以及选定老师设置的老师试点（[训练](training.zh-CN.md)第 2 节）；test 只在最后评测一次，不参与 prompt 调整、评委选择或学习率选择。两者都不参与学生训练和学习率选择。两个商品集合的来源见[数据](data.zh-CN.md)。

## 2. gold 校准集

gold 是 100 件商品，文件在 `data/eval/gold/`，商品是 `product_items.jsonl`。

**400 条广告。** 4 个模型各为每件商品写 1 条（[scripts/generate_candidates.py](../scripts/generate_candidates.py)）：

| 别名 | 模型 | 来源 |
|---|---|---|
| `qwen_local` | `qwen3.5:2b` | 本地 Ollama |
| `gemma_31b` | `gemma-4-31b-it` | Google |
| `glm53_flash` | `glm-5.3-flash` | 智谱 |
| `longcat` | `LongCat-2.5` | LongCat |

4 个模型用同一个系统提示（英文短广告，一到两句，最好少于 25 词、最多 35 词，只用资料里有依据的信息），temperature 0.2。商品资料由 `render_product_information` 渲染成文本：商品名、类别、features、description 和筛选后的 details，不发价格、评分和图片。生成失败的条目用 [retry_failed_candidates.py](../scripts/retry_failed_candidates.py) 按原设置补跑，最终 400 条全部成功。结果在 `results_<别名>.jsonl`，prompt、模型和参数记在 `manifest.json`。

现有 400 条不需要再调用 API。要另做一批生成，指定新的输出目录：`generate_candidates.py --input data/eval/gold/product_items.jsonl --output-dir artifacts/generation/<新运行>`；补跑这批的失败条目用 `retry_failed_candidates.py --source-dir artifacts/generation/<新运行>`。`generate_candidates.py` 拒绝覆盖已有文件；`retry_failed_candidates.py` 在原运行目录里直接修复，第一次修复前把原文件复制到同级目录 `<目录名>_original/`。两条命令都不会动 `data/eval/gold/` 里的冻结数据。

**100 个 pair**（[build_candidate_pairs.py](../scripts/build_candidate_pairs.py)）。每件商品抽 1 对：用 seed 42 为每个商品单独建随机数生成器，从 4 个模型中均匀抽 2 个。六种模型组合的数量是随机的，没有强行配平，见 `candidate_pairs.manifest.json`。

**130 条 rubric 样本**（[build_rubric_sample.py](../scripts/build_rubric_sample.py)）。取 `qwen_local` 的全部 100 条，再用 seed 20261123 抽 30 件不同商品，Gemma、GLM、LongCat 各分 10 件，取该模型在该商品上的广告。130 条打乱后编号为 `rubric_item_001` … `rubric_item_130`。标注结果中，18 条冲突全部来自 `qwen_local`，另外 30 条都没有冲突，可以用来检查评委的误报。

## 3. 人工标注

两套标注都由一位标注者（zhou）完成，在本地网页标注台上进行。标注台读写的就是 `data/eval/gold/` 里的文件，每次点击即保存，不调用任何模型。

### 3.1 pairwise

```bash
PYTHONPATH=src .venv/bin/python tools/pairwise_annotation.py
```

打开 http://127.0.0.1:8765/?annotator_id=zhou 。

![pairwise 标注台](images/pairwise-workbench.png)

- 页面显示商品资料和两条广告，隐藏模型名称；每次进入一对时随机决定左右，保存时按候选 ID 记录赢家，所以左右位置不影响结果。
- 必须二选一，没有平局。判断时考虑事实是否有依据、信息是否具体有用、表达是否清楚自然简洁；写得多不等于写得好。理由可选；已输入但还没保存的理由作为草稿存在同目录的 `pairwise_drafts_<annotator>.json`（这个文件不被 Git 忽略）。
- 标签在 `pairwise_annotations_zhou.jsonl`（PairwiseResult 的人工记录，`annotation_set_id = gold_pairwise_v2`，`protocol_version = pairwise-v0.1`）。
- 标完 100 对后，用模型辅助复核了一遍，其中 **15 条经标注者确认后修改**。原始标签和复核记录只在本地保存。
- 人工能看到商品资料，pairwise 评委看不到，两者的输入条件不完全相同。

### 3.2 rubric

```bash
PYTHONPATH=src .venv/bin/python tools/rubric_annotation.py
```

打开 http://127.0.0.1:8766/?annotator_id=zhou 。

![rubric 标注台](images/rubric-workbench.png)

- 页面左边是商品资料（与生成时发给模型的文本相同），右边是一条广告，隐藏模型名称。选中广告里的文字，会在资料中高亮所有匹配处，方便查对。
- 只标一项：`factual_support`，即广告是否与资料冲突。规则见 [Rubric](rubric.zh-CN.md)。判为冲突时，理由要写出冲突的广告原文和资料原文。
- 标签在 `rubric_annotations_zhou.jsonl`（RubricResult 的人工记录，`annotation_set_id = gold_rubric_v1`，`protocol_version = rubric-v0.2`）。结果是 18 条冲突，全部来自 `qwen_local`；其他三个模型的 30 条都没有冲突。

### 3.3 共同的限制

- **单人标签**：没有第二位标注者，不能当作共识标签。
- **pairwise 标签经过复核**：15 条修改是看过模型意见后做的。
- **rubric 规则和标签来自同一批数据**：v0.2 的边界裁定是在这 130 条上定下来的，见 [Rubric](rubric.zh-CN.md) 的"局限"。

两个标注台都用文件锁、修订号比对和原子写入防止多个页面同时写坏文件；换一个 `annotator_id` 会写到独立的文件。标注台只监听 127.0.0.1，没有登录：`annotator_id` 只决定写哪个文件。

**注意：默认打开的就是正式标签。** 在里面改动会改变 gold 数据的哈希，之后要更新对应的 manifest 并重建比较统计（否则 `validate_gold_data.py` 会报错）。rubric 标签可以用 `compare_rubric.py` 重建统计；pairwise 标签没有重建脚本，gold manifest 和 `results/pairwise/comparison/` 里的 metrics、manifest 都要手工更新。另一位标注者应使用自己的 ID，例如网址用 `?annotator_id=chengkai`，或启动时加 `--annotator chengkai`，标签写到独立的 `pairwise_annotations_chengkai.jsonl` 或 `rubric_annotations_chengkai.jsonl`。

## 4. LLM 评委

两个评委共用同一个模型客户端（[shared/llm.py](../src/adgenius/shared/llm.py)）、同一套运行方式和输出布局。

### 4.1 pairwise 评委

- **入口**：[scripts/evaluate_pairwise.py](../scripts/evaluate_pairwise.py)，实现在 [eval/pairwise.py](../src/adgenius/eval/pairwise.py)。
- **协议** `pairwise-v0.2`，prompt 是 [system_v2.txt](../prompts/eval/pairwise/system_v2.txt) 和 [user_v2.txt](../prompts/eval/pairwise/user_v2.txt)：问哪条广告对刷信息流的读者传达得更好，考虑清楚、有用的具体信息、吸引力、自然和聚焦。评委只看两条广告的文字，看不到商品资料、模型名称、ID 或人工标签。
- **两个顺序**：每对按 AB、BA 各请求一次，两次相互独立。评委回答 `"1"` 或 `"2"` 加一两句理由，脚本再映射回固定的候选 ID。合并两个顺序：

  | 状态 | 含义 |
  |---|---|
  | `stable` | 两次都成功，选了同一条 |
  | `order_inconsistent` | 两次都成功，但选的不同。这反映顺序效应，常出现在质量接近的配对上；不会重试到一致。Bradley–Terry 记分时算作平局（0.5） |
  | `incomplete` | 至少一个顺序失败或缺失 |

### 4.2 rubric 评委

- **入口**：[scripts/evaluate_rubric.py](../scripts/evaluate_rubric.py)，实现在 [eval/rubric.py](../src/adgenius/eval/rubric.py)。
- **协议** `rubric-v0.2`，只判 `factual_support`。prompt 是 [system_v1.txt](../prompts/eval/rubric/system_v1.txt)（写入 v0.2 的核心规则和订书机示例，不含边界裁定表）和 [user_v1.txt](../prompts/eval/rubric/user_v1.txt)（商品资料加一条广告）。商品资料的渲染与生成、人工标注时相同；评委看不到模型名称、ID、人工标签和其他广告。
- **输出**：一个 JSON 对象，字段为 `value`（布尔，`false` 表示冲突）、`conflicts`（列表，每项是 `ad` 和 `information` 两段原文）和 `reason`。写入结果时，引用的原文并入 `reason`，格式为 `<理由> | conflicts: ad "…" vs information "…"`。按标注规则，判了冲突却没有引用原文的不应算冲突；但正式统计仍按评委的 `value` 计为冲突，只把这类条目单独计数（`false_without_quoted_conflict`）。把它们改算为无冲突的敏感性分析见[结果](results.zh-CN.md)第 4.2 节。
- **两种输入**：默认判 130 条 rubric 样本，用来和人工标签比较；加 `--candidates <生成文件…> --products <商品文件>` 时，判这些文件里每条有文字的广告（包括截断的），用来评测生成模型；生成失败（`failed`）的条目没有广告可判，会跳过，并在 `skipped_failed_generations` 中按系统计数。`--generator-names` 给每个文件指定一个短名。

### 4.3 配置

每个评委一个配置文件，在 `configs/eval/`。各家的推理参数不同，换评委时要换配置文件，不能只改模型别名。

| 评委 | pairwise 配置 | rubric 配置 | 推理设置 |
|---|---|---|---|
| DeepSeek（`deepseek-flash`，默认） | `pairwise.toml`、`pairwise_deepseek.toml` | `rubric_deepseek.toml` | 关闭 thinking，temperature 0，最多 1,024 输出 token |
| GPT-6 Luna（`gpt-6-luna`） | `pairwise_gpt6_luna.toml` | `rubric_gpt6_luna.toml` | reasoning effort none，temperature 0，最多 1,024 |
| Qwen Flash（`qwen3.7-flash`） | `pairwise_qwen.toml` | `rubric_qwen.toml` | 关闭 thinking，temperature 0，最多 1,024 |
| Claude Haiku（`claude-haiku-5-5`） | `pairwise_claude.toml` | `rubric_claude.toml` | adaptive thinking，effort low，不设 temperature，最多 2,048 |

括号里是各家的模型 ID；`configs/models.toml` 里的别名分别是 `deepseek`、`gpt6_luna`、`qwen`、`claude`。Claude 用原生 JSON schema 输出，其他三家用 JSON mode 加本地校验。密钥放在 `.env`，见根目录 README。

### 4.4 运行、重试与续跑

```bash
# 只核对输入和输出位置，不需要密钥，不调用 API
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new --dry-run

# 先用 --limit 小规模试跑（试跑选中的 pair 不同，必须用单独的 run ID）
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new_pilot --limit 2

# 全量
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --run-id deepseek_gold_new
```

- **输出**：标准结果写到 `results/<pairwise|rubric>/<run_id>/`，进 Git；调用日志写到 `artifacts/<pairwise|rubric>/<run_id>/calls.jsonl`，只在本地。pairwise 的结果目录有 `results.jsonl`、`decisions.jsonl`、`metrics.json`、`manifest.json`；rubric 的有 `results.jsonl`、`metrics.json`、`manifest.json`。
- **并发**：`--workers`，pairwise 默认 8，rubric 默认 6。并发数不影响结果，续跑时可以改。pairwise 在结果目录和日志目录上加了进程锁（`.run.lock`），同一 run ID 再开第二个进程会直接报错；rubric 没有进程锁，同一 run ID 不要同时开两个进程。
- **重试**：pairwise 每个顺序最多 4 次（超时、408、429、5xx 会自动重试；JSON 无效、拒答、截断记为失败，重跑时再试）。rubric 每条最多 4 次，间隔 2、4、8 秒，网络错误和 JSON 解析失败都重试；仍失败的记为 `judge_failed`。这些是评委自己的尝试次数。rubric 的每次尝试内部，模型客户端还会对临时 HTTP 错误最多再重试 2 次（客户端默认值：超时 60 秒，`max_retries` 2）；pairwise 关掉了客户端重试（`max_retries = 0`），超时 90 秒。
- **续跑**：每次尝试立即追加到调用日志并落盘，日志是续跑的依据。用同一个 run ID 重跑，已成功的保留，只补失败或缺失的。结果文件在运行中最多每 15 秒刷新一次，结束或中断时按输入顺序完整写出。
- **何时换 run ID**：manifest 记录了输入、prompt、配置、代码和 schema 的哈希。其中任何一项变了，续跑会被拒绝，必须换新的 run ID。不要为了续跑改旧的 manifest。
- **随机性**：即使 temperature 为 0，同一对重判时约有 5% 的结论会变（仓库外的一次并发测试）。重新调用评委不保证得到相同的判断，冻结的结果文件才是实验记录。

## 5. 评委校准与选择

四个评委在 gold 上各跑一遍，与人工标签比较。这些校准运行没有各自的 `metrics.json`，统计在 `results/pairwise/comparison/` 和 `results/rubric/comparison/`。两项都选 **DeepSeek**（`deepseek-flash`，即 DeepSeek-V4.1-Flash）作为默认评委。

### 5.1 pairwise

| 评委 | 与人工一致率（两个顺序平均） | 两个顺序一致 | 顺序一致且与人工一致 | 失败尝试 | 平均延迟 |
|---|---:|---:|---:|---:|---:|
| **DeepSeek** | **83.5%** | 87% | **77/100** | 0 | **1.25 s** |
| GPT-6 Luna | 80.0% | **92%** | 76/100 | 0 | 1.66 s |
| Qwen Flash | 79.0% | 72% | 65/100 | 0 | 1.56 s |
| Claude Haiku | 73.5% | 87% | 67/100 | 2 | 1.68 s |

- 一致率先在每件商品内平均 AB、BA 两个顺序，再在 100 件商品间平均。
- DeepSeek 与人工最一致，顺序效应低，没有失败，最快；它和学生、老师不属于同一个模型家族。
- DeepSeek 只对 Claude 的领先是显著的。一致率之差的 95% 区间（按商品配对 bootstrap，10,000 次）：对 GPT 是 −2.0 到 +9.0 个百分点，对 Qwen 是 −0.5 到 +9.5，对 Claude 是 +2.5 到 +17.5。所以选 DeepSeek 而不选 Qwen，主要依据是顺序一致率（87% 对 72%）和两个顺序一致且与人工相同的对数（77 对 65）。
- DeepSeek 选先看到那条的比例为 44.5%。

完整数字见 [results/pairwise/comparison/report.md](../results/pairwise/comparison/report.md)。

### 5.2 rubric

正类是"冲突"。kappa 扣除了偶然一致：人工 86.2% 为无冲突，评委全判无冲突时一致率也有 0.862，但 kappa 为 0，所以两者要一起看。

| 评委 | 一致率 [95% 区间] | kappa [95% 区间] | 抓到 / 18 | 误报 | 失败尝试 |
|---|---|---|---:|---:|---:|
| **DeepSeek** | **0.938** [0.892, 0.977] | **0.716** [0.504, 0.884] | 12 | **2** | 0 |
| GPT-6 Luna | 0.915 [0.862, 0.962] | 0.669 [0.460, 0.836] | 14 | 7 | 0 |
| Claude Haiku | 0.915 [0.862, 0.962] | 0.653 [0.435, 0.834] | 13 | 6 | 0 |
| Qwen Flash | 0.746 [0.669, 0.823] | 0.047 [−0.123, 0.241] | 4 | 19 | 24 |

区间为逐条 bootstrap，10,000 次，seed 20261124。统计由 [compare_rubric.py](../scripts/compare_rubric.py) 写入 `results/rubric/comparison/`。

- DeepSeek 一致率和 kappa 最高，**误报最少**。用评委比较生成模型时，误报会冤枉好广告，所以误报少比多抓几条更重要。
- DeepSeek 的弱点是**漏判**：18 条人工冲突只抓到 12 条（召回率 0.67，95% 区间 0.44–0.88），所以它判出的冲突率偏低，适合比较系统之间的高低，不适合当作绝对冲突率。
- DeepSeek、GPT、Claude 的区间大幅重叠，130 条不足以说明三者有显著差异。Qwen 的 kappa 接近 0，判断接近随机，24 次失败都是 JSON 没写完，其中 23 次输出达到了 1,024 token 上限。
- 在人工判为无冲突的 30 条其他模型广告上，DeepSeek 和 GPT 没有误报，Claude 误报 1 条，Qwen 误报 5 条。
- Claude 有 2 条判了冲突却没有引用原文；按规则改为无冲突后，一致率 0.931、kappa 0.703，仍低于 DeepSeek。Qwen 也有 1 条这样的（063），改后一致率 0.754、kappa 0.056。

三个较强评委都漏判或多数漏判的例子：

| item | 情况 | 漏判的评委 |
|---|---|---|
| 087 | 资料中高度范围一处写 44.9，其余写 42.9；文案写 42.9，评委按"多数一致"判为无冲突 | 三个都漏 |
| 102 | 文案写 "each set includes 100 screws"，资料是一盒 100 套 | 三个都漏 |
| 028 | 文案写 "brand-new"，标题写 "Remanufactured" | DeepSeek、Claude |
| 016 | 文案说内部是不锈钢，资料说内部是防刮衬里 | DeepSeek、Claude |

### 5.3 校准的局限

- 只对一位标注者校准；pairwise 标签含 15 条复核修改。
- rubric 规则、评委选择用的是同一批 130 条，报告的一致率偏乐观。item 016 的人工标签是看过评委结果后改的；改前（17 条冲突）DeepSeek 仍然第一（0.946 / kappa 0.744），GPT 和 Claude 的先后对调。
- rubric 评委主要在 `qwen_local` 那类错误上验证过；对训练后学生可能出现的其他错误，判得准不准不知道。
- gold 上四次 rubric 运行是用一个探索版脚本跑的，prompt、设置、解析和重试与仓库脚本相同，之后按仓库格式导入；导入时重新分配了 trace ID，没有调用时间和延迟，见各运行 manifest 的 `provenance`。

## 6. test 上的 10 个系统

test 是 1,000 件商品（`data/eval/test/product_items.jsonl`），每个系统对每件商品写 1 条广告：

| 系统 | 说明 | 生成文件 |
|---|---|---|
| `base` | 训练前的 Qwen3.5-0.8B | `results/training/test_references_v1/generations/test/student_untrained.jsonl` |
| `sft_1k` … `sft_8k` | SFT 在 1k/2k/4k/8k 训练商品处的 checkpoint | `results/training/sft_formal_v1/generations/test/scale_*.jsonl` |
| `opd_1k` … `opd_8k` | OPD 同样四个点 | `results/training/opd_formal_v1/generations/test/scale_*.jsonl` |
| `teacher_397b` | Qwen3.5-397B 老师 | `results/training/test_references_v1/generations/test/teacher_qwen397b.jsonl` |

- **学生（9 个系统）**：在 GPU 上用 vLLM 贪心生成，temperature 0，最多 200 token，关闭思考。prompt 与训练时相同，系统提示与 gold 相同。
- **老师**：[generate_teacher_test.py](../scripts/generate_teacher_test.py)，与训练数据的老师设置相同（temperature 1.0，最多 512 token，关闭思考）。
- 每个系统对每件商品只生成一次，不根据内容重新生成。结果按 GenerationResult v1.1 保存：因长度上限停下但写出了文字的记为 `truncated`，保留原文、照常评测。10,000 条中没有失败，截断 23 条（`base` 21 条，`opd_1k`、`opd_2k` 各 1 条）。

训练和 checkpoint 见[训练](training.zh-CN.md)。

## 7. 广告质量：比较设计与 Bradley–Terry

### 7.1 Bradley–Terry 模型

给每个系统一个分数 s，A 胜 B 的预期概率只由分差决定：

P(A 胜 B) = 1 / (1 + e^−(s_A − s_B))

分差 0 对应 50%，1 约 73%，2 约 88%。用 MM 算法（Hunter 2004）在所有比较上求最大似然，没有直接比过的两个系统也能通过中间系统放到同一把尺子上。

- **每一对怎么记分**：两个顺序都赢记 1，结论相反记 0.5（平），都输记 0。评委有一个顺序失败的不计分、单独计数，可以续跑补齐。
- **基准**：设计中的 `anchor` 系统（`base`）固定为 0 分，分数只有差值有意义。
- **伪计数**：每组对比加 0.5 个虚拟平局，一方全胜时分数也有限；每组 1,000 对时影响可忽略。
- **区间**：按商品 bootstrap 2,000 次，同一商品在各组的判断一起重抽，每次重新拟合。
- **吻合检查**：用拟合分数算出每组的预测胜率，看是否落在观察胜率的区间内。只有比较图有环（cycle rank > 0）时才有意义；落在区间外说明"一个系统一个分数"不足以描述这些比较，这时以各组的直接胜率为准。

### 7.2 比较设计

设计文件是 [configs/eval/bt/test_sft_opd_v1.toml](../configs/eval/bt/test_sft_opd_v1.toml)：列出 10 个系统的生成文件、锚点和要比较的组合。每组都用全部 1,000 件商品，共 16 组：

| 类别 | 对比 | 组数 | 作用 |
|---|---|---:|---|
| 主结论 | OPD 对 SFT，1k / 2k / 4k / 8k | 4 | 同规模下哪种方法更好 |
| 规模链 | SFT 1k–2k、2k–4k、4k–8k；OPD 同样三组 | 6 | 每多一倍数据提升多少 |
| 起点 | `base` 对 SFT 1k、OPD 1k、SFT 8k、OPD 8k | 4 | 训练带来多少提升 |
| 参照 | 老师对 SFT 8k、老师对 OPD 8k | 2 | 离老师还有多远 |

16 组、10 个系统，cycle rank 为 7，吻合检查有意义。老师只和 8k 比，因为设计时预计学生对老师的胜率很低，和小规模比很可能碰到地板。早期方案里的 GLM 参照被去掉了：问题是哪种方法更好地传递了这个老师的能力，起点和老师已经定出了尺子的两端。

**设计在 test 上的任何评委调用之前提交**（提交 `e1c2057`），之后没有修改。

### 7.3 配对

[build_bt_pairs.py](../scripts/build_bt_pairs.py)（实现在 [eval/bradley_terry.py](../src/adgenius/eval/bradley_terry.py)）按设计生成配对：

1. 检查 16 组对比把 10 个系统连通，每个被比较的系统在每件商品上都有生成记录；缺记录时直接报错，应先补齐生成。
2. 一方生成失败（`failed`）的商品不送评委，直接判失败方输；双方都失败判平（forfeit）。本次没有失败，所以 16 组 × 1,000 = **16,000 对**。
3. 商品顺序用 seed 20261124 打乱，输出按商品交错排列，`--limit` 试跑也能覆盖每组对比。`pair_id` 由设计名、商品和两个 `candidate_id` 派生。
4. 写出 `data/eval/test/bt_pairs_test_sft_opd_v1.jsonl`（CandidatePair）和 manifest，拒绝覆盖。

### 7.4 评委与统计

用冻结的 pairwise 评委判这 16,000 对（32,000 次调用，全部成功），不带人工标签：

```bash
# 当时实际用的命令；重跑要换新的 --run-id
PYTHONPATH=src .venv/bin/python scripts/evaluate_pairwise.py --pairs data/eval/test/bt_pairs_test_sft_opd_v1.jsonl --no-human-annotations --run-id deepseek41_test_sft_opd_v1 --workers 32
```

然后用 [summarize_bt.py](../scripts/summarize_bt.py) 拟合，不调用 API，几秒完成。它写出 `results/bt/test_sft_opd_v1/`：`metrics.json`（每个系统的分数和区间；每组的胜/平/负、胜率和区间、BT 预测胜率）、`report.md` 和记录所有输入哈希的 `manifest.json`。

## 8. 事实准确：test 上的 rubric

用冻结的 rubric 评委判 10 个系统的全部 10,000 条广告，在同一次运行中完成（`deepseek41_rubric_v1_test`，10,000 次调用全部一次成功）：

```bash
# 当时实际用的命令；重跑要换新的 --run-id
R=results/training/test_references_v1/generations/test
S=results/training/sft_formal_v1/generations/test
O=results/training/opd_formal_v1/generations/test
PYTHONPATH=src .venv/bin/python scripts/evaluate_rubric.py \
  --candidates $R/student_untrained.jsonl $S/scale_{1k,2k,4k,8k}.jsonl $O/scale_{1k,2k,4k,8k}.jsonl $R/teacher_qwen397b.jsonl \
  --products data/eval/test/product_items.jsonl --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --run-id deepseek41_rubric_v1_test --workers 32
```

`metrics.json` 给出每个系统的冲突率，以及同一批商品上两两系统的冲突率差。每个系统每件商品只有一个 0/1 结果，所以按商品 bootstrap 的区间可以**精确算出**，不用抽样（`bootstrap.method = "exact"`）。比较两个系统时，看配对差的区间是否跨过 0，比分别看两个系统各自的区间更准确。某个系统一条冲突都没有时，它的区间会退化成 [0, 0]，这不说明结果没有不确定性。

## 9. 下结论的规则（事先定好，后加一条）

- 只有区间不包含"没有差别"（胜率 0.5、冲突率差 0）时，才说一方更好；否则写"没有证据表明两者有差别"。区间上端或下端恰好是 0 的，写"在边界上"。**这一句是看到 test 结果之后才加的**，在提交 `7385c26` 中与"冲突率区间改为精确计算"一起加入。事先定好的规则（提交 `e1c2057`）只有前一句；按那条规则，8k 的冲突率差 [−3.8, 0.0] 应写成"没有证据表明两者有差别"。见[结果](results.zh-CN.md)第 1 节。
- 两种方法都只训练了 1 个种子。区间只反映商品抽样的波动，不反映重新训练的波动，所以结论一律写成"在单种子下"，差距较小时说明它可能来自训练随机性。
- 评委判出的冲突率偏低（漏判约三分之一），只用来比较系统之间的高低。
- 输出长度（平均词数、超过 35 词的比例、截断数）只作描述，不参与判断，数字见[正式训练报告](../results/training/formal_v1_report.md)。方案里的其他描述性护栏指标（照抄标题的比例、开头多样性、老师给整条广告的 log-prob）没有计算。人工盲评和逐 token 的案例分析本轮没有做。

## 10. 复现

| 步骤 | 命令 | 是否调用 API |
|---|---|---|
| 重建 pair 和 rubric 样本 | `build_candidate_pairs.py --input data/eval/gold/results_*.jsonl --products data/eval/gold/product_items.jsonl --output <新路径>`、`build_rubric_sample.py --output <新路径>`，再与冻结文件比较。抽样脚本不加 `--output` 时会直接覆盖冻结样本 | 否 |
| 核对 gold 数据、人工标签和校准统计 | `validate_gold_data.py` | 否 |
| 重算 rubric 校准统计 | `compare_rubric.py --output-dir /tmp/rubric_comparison_check`；不加 `--output-dir` 会覆盖正式结果 | 否 |
| 生成 test 配对 | `build_bt_pairs.py --design configs/eval/bt/test_sft_opd_v1.toml --check` 查看计划；去掉 `--check` 并加 `--output /tmp/bt_pairs_check.jsonl` 写出（默认路径已有冻结文件，脚本拒绝覆盖） | 否 |
| 重算 BT 分数 | `summarize_bt.py --design … --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check` | 否 |
| 重算 test 冲突率 | `summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test --generator-names … --output /tmp/rubric_check.json` | 否 |
| 重新调用评委 | `evaluate_pairwise.py`、`evaluate_rubric.py`，用新的 run ID | 是，结果不保证相同 |

所有命令都从仓库根目录执行，前缀 `PYTHONPATH=src .venv/bin/python scripts/`。`summarize_rubric.py` 会先核对 manifest 中记录的输入哈希；调用次数和 token 只在本地日志里，它沿用旧 `metrics.json` 中的值。
