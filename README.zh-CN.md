# AdGenius+

[English](README.md) | **简体中文**

AdGenius+ 比较两种把大老师模型（Qwen3.5-397B）蒸馏到小学生模型（Qwen3.5-0.8B）的方法，任务是为 Amazon Office Products 商品写简短广告：

- **SFT**：用老师写的广告做监督微调；
- **OPD**：在线策略蒸馏，学生自己采样广告，老师逐 token 打分。

两种方法都用先经人工标签校准过的 LLM 评委评测：pairwise 评委评广告质量，再用 Bradley–Terry 模型汇总；rubric 评委检查广告是否与商品资料冲突。

📄 论文：[终稿](docs/AdGenius_final_report.pdf) · [初稿](docs/AdGenius_first_draft.pdf) · 🎬 视频：[YouTube](https://youtu.be/o89ZWFwIx38) · [B 站](https://www.bilibili.com/video/BV1EpCWzoEoq/) · 完整 test 评测结果：[docs/results.zh-CN.md](docs/results.zh-CN.md)

## 主要结果

1,000 件留出的 test 商品，10 个系统（SFT 和 OPD 在 1k/2k/4k/8k 训练商品处的 checkpoint、未训练学生、老师），共 32,000 次 pairwise 判断、10,000 次 rubric 检查。所有训练**只用了一个种子**。

| 规模 | OPD 对 SFT 的胜率 [95% 区间] | 冲突率 OPD / SFT | 差值 OPD − SFT，百分点 [95% 区间] |
|---|---|---|---|
| 1k | 0.486 [0.46, 0.51] | 7.7% / 11.4% | **−3.7** [−5.9, −1.5] |
| 2k | **0.467** [0.44, 0.49] | 7.9% / 10.9% | **−3.0** [−5.2, −0.8] |
| 4k | 0.493 [0.47, 0.52] | 7.5% / 9.2% | −1.7 [−3.7, +0.3] |
| 8k | **0.446** [0.42, 0.47] | 6.1% / 8.0% | −1.9 [−3.8, 0.0] |

胜率的算法：OPD 在两个顺序都赢记 1，两个顺序结论不同记 0.5。区间是按商品重抽样的 bootstrap 区间，冲突率差的区间是精确计算的。加粗表示区间不包含"没有差别"（胜率 0.5、差值 0）。8k 冲突率差的区间上端正好是 0，结果文档记为"在边界上"；这条判定是看到结果之后才加的（见 [docs/results.zh-CN.md](docs/results.zh-CN.md) 第 1 节）。

- **质量偏向 SFT，事实准确性偏向 OPD。** 胜率的点估计在所有规模上都偏向 SFT，2k 和 8k 显著。OPD 被评委判为与商品资料冲突的比例，点估计在所有规模上都更低，1k 和 2k 显著，8k 在边界上，4k 不显著。
- **大部分提升来自前 1k 个商品。** 对未训练学生，SFT 1k 和 OPD 1k 的胜率分别为 0.88 和 0.87，冲突率从 17.9% 降到 7.7%–11.4%。数据再多整体上仍有提升，但幅度更小，有几档没有显著变化；OPD 的冲突率即使从 1k 到 8k 也没有显著下降。
- **老师仍明显领先**：Bradley–Terry 分数 3.53，SFT 8k 为 2.80，OPD 8k 为 2.61；老师冲突率 2.8%。
- **两个评委为什么方向相反**：pairwise 评委只看两条广告、不看商品资料，发现不了与商品冲突的说法。后续检查表明，它也并不偏爱这类广告。在 SFT 两个顺序都赢了 OPD 的商品中，获胜的 SFT 广告在 1k、2k、4k、8k 的冲突比例分别是 10.2%、9.1%、7.8% 和 5.4%，而两个顺序都输掉的 SFT 广告冲突更多。评委只是不会因为冲突扣分，所以质量和事实准确性要分开测（[报告](results/analysis/disagree_test_sft_opd_v1/report.md)）。
- **这个取舍经得起另外两项检查。** 对八个主要检验做 Holm 校正后，8k 的质量差异和 1k、2k 的冲突差异仍然显著，取舍的两边都还在；2k 的质量差异不再显著，校正后 p 为 0.060（[报告](results/analysis/holm_test_sft_opd_v1/report.md)）。OPD 冲突更少也不是因为说得更少：按词汇层面的代理指标，OPD 广告并不比 SFT 广告空泛；把 OPD 按 SFT 的商品词数量分布重新加权后，冲突差距基本不变（[报告](results/analysis/specificity_test_sft_opd_v1/report.md)）。

2–5 个百分点的差距可能部分甚至全部来自训练随机性，一个种子无法排除。局限性见 [docs/results.zh-CN.md](docs/results.zh-CN.md) 第 6 节和论文。

## 评委与校准

| 评委 | 测什么 | 与人工的一致程度 | 说明 |
|---|---|---|---|
| Pairwise（DeepSeek，A/B 两个顺序） | 两条广告哪条更好 | 100 对校准样本上一致率 83.5% | [评测](docs/evaluation.zh-CN.md)、[四评委对比](results/pairwise/comparison/report.md) |
| Rubric（DeepSeek） | 广告是否与商品资料冲突（`factual_support`） | 130 条广告上一致率 0.938，Cohen's κ 0.716 | [评测](docs/evaluation.zh-CN.md)、[rubric v0.2](docs/rubric.zh-CN.md) |

这些一致率偏乐观：人工标签只来自一位标注者；100 条 pairwise 标签中有 15 条是在模型辅助复核后改的；rubric 规则和评委选择用的是同一批 130 条广告（[评测第 5.3 节](docs/evaluation.zh-CN.md)）。

Bradley–Terry 的比较设计在任何 test 评委判断之前提交（[configs/eval/bt/test_sft_opd_v1.toml](configs/eval/bt/test_sft_opd_v1.toml)，方法见 [docs/evaluation.zh-CN.md](docs/evaluation.zh-CN.md)）。

## 流程

```mermaid
flowchart LR
  A[Amazon Reviews 2023<br/>Office Products] --> B[划分<br/>校准 100 / test 1k<br/>训练 8k / dev 200]
  B --> C[校准集：<br/>4 个生成模型的广告]
  C --> D[人工标注：<br/>pairwise + rubric]
  D --> E[选定并冻结评委]
  B --> F[老师广告<br/>Qwen3.5-397B]
  F --> G[SFT]
  B --> H[OPD<br/>老师给学生采样打分]
  G --> I[1k/2k/4k/8k checkpoint]
  H --> I
  I --> J[在 test 上生成]
  E --> K[Pairwise 评委 → Bradley–Terry]
  E --> L[Rubric 评委 → 冲突率]
  J --> K
  J --> L
```

## 仓库结构

```text
src/adgenius/   共享 LLM 客户端和商品渲染（shared/），评委和统计（eval/）
scripts/        数据准备、生成、评委、BT 汇总；训练在 sft/、opd/、formal/
tools/          本地网页标注台，用于人工 pairwise 和 rubric 标注
configs/        模型端点（models.toml）、评委配置和 BT 设计（eval/）
prompts/        评委 prompt
metadata/       共享记录格式的 JSON schema
data/           划分、商品、校准（gold）集、训练数据、test 比较对
results/        逐条评委结果、统计和报告；训练输出和生成结果
docs/           方法、报告、论文终稿和初稿
tests/          离线测试
```

`artifacts/`（调用日志、缓存、checkpoint）、`deprecated/`（退役的试跑和旧数据）和 `.env` 只在本地，不进 Git。数据索引见 [data/README.md](data/README.md)，结果索引见 [results/README.md](results/README.md)。

## 文档

每篇文档都有中英文两版。

| 文档 | 内容 |
|---|---|
| [数据](docs/data.zh-CN.md) | 原始数据、划分、训练数据、老师广告、ID 关联、哪些能重建 |
| [评测](docs/evaluation.zh-CN.md) | gold 集、人工标注、评委及其校准、test 设计、Bradley–Terry、下结论的规则 |
| [Rubric](docs/rubric.zh-CN.md) | `factual_support` 的标注规则和边界情况 |
| [训练](docs/training.zh-CN.md) | SFT 和 OPD 的设置、选学习率、正式训练、工程经验、脚本 |
| [结果](docs/results.zh-CN.md) | 完整的 test 评测结果 |
| [开发说明](docs/development.zh-CN.md) | 仓库结构、Git 边界、记录格式、在代码中调用模型、测试 |

## 快速开始

需要 Python 3.11+。

```bash
python -m venv .venv && .venv/bin/python -m pip install -e .
```

下面的检查不需要 API Key，也不联网：

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

用已提交的评委结果重算 test 上的 Bradley–Terry 分数（约 5 秒）：

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_bt.py --design configs/eval/bt/test_sft_opd_v1.toml --results results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl --output-dir /tmp/bt_check
```

用已提交的 rubric 结果重算 test 上的冲突率和区间：

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_rubric.py --run-dir results/rubric/deepseek41_rubric_v1_test --generator-names base sft_1k sft_2k sft_4k sft_8k opd_1k opd_2k opd_4k opd_8k teacher_397b --output /tmp/rubric_check.json
```

`validate_gold_data.py` 会重新核对校准数据、人工标签和一致率统计。test 上的所有生成结果、评委结果和统计都已提交，不调用任何模型也能分析。

## 调用模型

把 `.env.example` 复制为 `.env`，填入需要的 Key。脚本会显式加载 `.env`；端点配置见 [configs/models.toml](configs/models.toml)。

| 别名 | 平台 / 环境变量 | 用途 |
|---|---|---|
| `deepseek` | DeepSeek，`DEEPSEEK_API_KEY` | pairwise 和 rubric 评委（默认） |
| `qwen397b` | 阿里云百炼，`DASHSCOPE_API_KEY` | 老师广告 |
| `qwen`、`claude`、`gpt6_luna` | 百炼、Anthropic、OpenAI | 校准阶段的候选评委 |
| `gemma_31b`、`glm53_flash`、`longcat`、`qwen_local` | Google、智谱、LongCat、本地 Ollama | 校准集的广告生成模型 |
| — | Tinker，`TINKER_API_KEY` | OPD 训练时老师的 log-prob |

```bash
PYTHONPATH=src .venv/bin/python scripts/llm_smoke.py --model deepseek
```

## 复现实验

| 步骤 | 入口 | 文档 |
|---|---|---|
| 数据划分和商品 | `scripts/build_data_split.py`、`build_test_products.py`、`build_train_split.py` | [数据](docs/data.zh-CN.md) |
| 校准集广告和比较对 | `scripts/generate_candidates.py`、`build_candidate_pairs.py` | [评测第 2 节](docs/evaluation.zh-CN.md) |
| 人工标注 | `tools/pairwise_annotation.py`、`tools/rubric_annotation.py` | [评测第 3 节](docs/evaluation.zh-CN.md) |
| 评委校准 | `scripts/evaluate_pairwise.py`、`evaluate_rubric.py`、`compare_rubric.py` | [评测第 4–5 节](docs/evaluation.zh-CN.md) |
| 老师数据 | `scripts/generate_teacher_data.py`、`generate_teacher_test.py` | [数据第 7 节](docs/data.zh-CN.md)、[评测第 6 节](docs/evaluation.zh-CN.md) |
| SFT / OPD 训练（Colab GPU） | `scripts/build_training_prompts.py`、`dev_generate.py`、`import_generation_outputs.py`、`scripts/sft/`、`scripts/opd/`、`scripts/formal/` | [训练](docs/training.zh-CN.md)、[训练报告](results/training/formal_v1_report.md) |
| Test 评测 | `scripts/build_bt_pairs.py`、`evaluate_pairwise.py`、`summarize_bt.py`、`evaluate_rubric.py --candidates`、`summarize_rubric.py` | [评测第 6–9 节](docs/evaluation.zh-CN.md)、[结果](docs/results.zh-CN.md) |

开发说明（文件布局、Git 边界、输入输出约定、记录格式、在代码中调用客户端）见 [docs/development.zh-CN.md](docs/development.zh-CN.md)。

## 数据与许可证

- 代码：[MIT](LICENSE)。
- 我们的人工标签、评委结果、统计、报告和文档：[CC BY 4.0](LICENSE-DATA.md)。
- 商品资料来自 **Amazon Reviews 2023** 的 Office Products 元数据（Hou et al., 2024，[arXiv:2403.03952](https://arxiv.org/abs/2403.03952)），不在我们的许可证范围内；第三方模型写的广告也可能受各平台条款约束。详见 [LICENSE-DATA.md](LICENSE-DATA.md)，其中也有引用格式。

## 作者

Zhou Yang、Chengkai Fang · CS 289A，UC Berkeley，2026 年秋季。
