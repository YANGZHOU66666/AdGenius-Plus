# 训练

[English](training.md) | **简体中文**

本文讲 SFT 和 OPD 两种蒸馏方法怎么设置、学习率怎么选、正式训练怎么跑，以及训练脚本在哪、怎么复现。训练数据的来源见[数据](data.zh-CN.md)，训练后在 test 上怎么评测见[评测](evaluation.zh-CN.md)，结果见[结果](results.zh-CN.md)。

各阶段的数字以 `results/training/` 下的报告和 manifest 为准：

| 阶段 | 报告 |
|---|---|
| OPD 选学习率 | [opd_lr_sweep_v1/report.md](../results/training/opd_lr_sweep_v1/report.md) |
| SFT 选学习率 | [sft_lr_sweep_v1/report.md](../results/training/sft_lr_sweep_v1/report.md) |
| 正式训练 | [formal_v1_report.md](../results/training/formal_v1_report.md) |

## 1. 研究问题

固定老师和商品 prompt，在短广告生成任务上比较 SFT 和 OPD：哪种方法能把更多广告质量传给 0.8B 学生？

**假设**：OPD 能在同一个商品上反复采样，并由老师逐 token 给出反馈，所以商品少时可能更省数据；商品多了以后 SFT 会逐渐追上。1k/2k/4k/8k 这条数据规模轴就是用来检验这一点的。

## 2. 老师

OPD 要求老师给学生采样出的每个 token 打 log-prob，所以老师必须和学生共用分词器，还要能对给定序列打分。GLM、LongCat 的分词器与学生不同，Qwen4-Max 只能通过 API 调用，都不能当 OPD 老师。Qwen3.5-397B-A17B 是 Qwen3.5 家族最大的模型，它和 0.8B、2B 的 `tokenizer.json` 完全一致（248,044 个词加 26 个特殊 token，`vocab_size` 248,320）。为了让两种方法用同一个老师，SFT 也用 397B。

**老师试点**（2026-11-16，DeepSeek 评委，gold 100 个商品，AB/BA 平均，括号内为 95% bootstrap 区间）：

| 候选 vs 参照 | 候选胜率 |
|---|---|
| 397B（关闭思考）vs GLM-5.3-Flash | 37.5%（30.5–45.0） |
| 397B（开启思考，预算 2048）vs GLM | 24.0%（18.0–30.0） |
| Qwen4-Max（关闭思考）vs GLM | 63.0%（55.5–70.5） |
| Qwen4-Max（开启思考）vs GLM | 55.0%（48.0–62.0） |
| 397B（关闭思考）vs Qwen3.5-2B | 96.0%（92.5–99.0） |

由此：老师和学生差距很大；关闭思考更好；397B 不是最强的写手，所以结论只能说"哪种方法更好地传递了**这个**老师的能力"。

397B 有两个部署：SFT 的老师广告由阿里云百炼生成，OPD 的打分走 Tinker。Tinker 上的 397B 给百炼 397B 写的广告打出的平均 log-prob 为 −0.15 到 −0.31，本地 2B 给出 −1.14。这与两边是同一个模型的预期一致，但只能说明百炼的输出在 Tinker 的 397B 上得分高，不能证明两个部署等价；原计划的逐 token 比较没有做，等价性待确认。

## 3. 两种方法

| | SFT | OPD |
|---|---|---|
| 训练信号 | 老师写好的广告（离线模仿） | 老师对学生自己采样的逐 token 打分 |
| 实现 | TRL `SFTTrainer`，只对广告部分计算交叉熵 | TRL `ServerDistillationTrainer`，老师经兼容 vLLM 接口的代理访问 Tinker |
| 每个 prompt | 1 条老师广告 | 学生采样 4 次 |
| 损失 | 交叉熵 | 广义 JSD：`beta=1` 只用采样 token 的分数（反向 KL）；`beta=0.5` 另外引入老师首选的 token。选定 `beta=0.5` |

## 4. 固定设置

| 项目 | 设置 |
|---|---|
| 学生 | `Qwen/Qwen3.5-0.8B`，以纯文本模型加载，全参训练 |
| 老师 | Qwen3.5-397B-A17B，关闭思考，temperature 1.0，top_p 1.0 |
| prompt | gold manifest 中冻结的生成系统提示 + `render_product_information`，与 gold 候选和老师广告完全相同 |
| chat template | `enable_thinking=False`，训练与推理一致 |
| 精度与优化器 | fp32 主权重、bf16 混合精度，AdamW（fused） |
| 批次与显存 | SFT micro batch 4 × 梯度累积 10；OPD micro batch 16 × 梯度累积 10；都开启 gradient checkpointing |
| 调度 | 3 步 warmup，之后学习率恒定 |
| 每步数据 | SFT 40 条；OPD 40 个 prompt × 4 次采样 = 160 条。1k/2k/4k/8k 都落在整步上 |
| 数据顺序 | 按 rank；`[0,1k)`、`[1k,2k)`、`[2k,4k)`、`[4k,8k)` 四块各自用种子 20261123 打乱，块与块之间不变 |
| 种子 | 两种方法都只用 20261123 |
| 长度上限 | 训练和生成都是 4096 token（见第 6 节） |
| OPD 采样 | 学生每个 prompt 采样 4 次，temperature 1.0，每条最多 128 token；`loss_top_k=1` |

数据只过一遍，warmup 后学习率恒定，所以第 25/50/100/200 步的 checkpoint 等同于"只用前 1k/2k/4k/8k 个商品训练"的结果，不需要另外挑选 checkpoint。

## 5. 选学习率

两种方法用同一套事先定好的规则，评委与 test 评测相同（DeepSeek，pairwise-v0.2）：

1. 每个候选学习率用训练集前 1k 个商品训练一次，单种子。
2. 训练中 loss 发散或出现 NaN 的候选直接排除（只有 SFT 的脚本实现了这项检查；OPD 没有候选发散）。
3. 剩下的候选两两比较，每对在 200 个 dev 商品上按 AB、BA 各评一次。
4. 每个候选的得分是它两场比较的平均胜率，选得分最高的；如果它对第二名的胜率区间（按商品 bootstrap）包含 50%，视为打平，取较小的学习率。
5. OPD 在每个 beta 内按上一条选出学习率，再让两个 beta 的胜者对决；对决胜率的区间包含 50% 时选 `beta=1`（更简单也更便宜，不需要取老师首选的 token）。
6. 选定后从头训练到 8k；所有规模沿用这个学习率。

训练 loss 只用来监控，不参与选择。dev 上没有计算 loss 或 KL，老师在 dev 上的广告只作参照。

| | 候选 | 结果 |
|---|---|---|
| OPD（2026-11-23） | `beta` ∈ {1, 0.5} × 学习率 ∈ {5e-7, 1e-6, 2e-6} | `beta=0.5`、2e-6。两个 beta 组内都是 2e-6 胜出；组间对决 `beta=0.5` 胜率 0.62（95% 区间 0.56–0.68） |
| SFT（2026-11-24） | 5e-6、1e-5、2e-5 | 5e-6。平均胜率最高的 1e-5（0.52）对第二名 5e-6 的区间含 50%，按规则取较小的；三场比较的区间都含 50% |

OPD 的学习率候选比 SFT 小一个量级，依据是冒烟测试（第 8 节）。选学习率时的 1k checkpoint 都没有保留，正式训练从头开始。

**两种方法选出的学习率都在网格边缘**：2e-6 是 OPD 试过的最大值，5e-6 是 SFT 试过的最小值（SFT 的 `selection.json` 记为 `at_grid_edge: true`）。两种方法更好的学习率都可能在网格之外，所以 SFT 与 OPD 的比较以这两个网格为前提（[结果](results.zh-CN.md)第 6 节）。

## 6. 正式训练

2026-11-24，两种方法按上面的设置从头训练 200 步到 8k，一次跑完，没有中断或续训。

| | SFT | OPD |
|---|---|---|
| 设置 | 学习率 5e-6 | `beta=0.5`，学习率 2e-6，Tinker 老师（top1 模式） |
| 硬件 | Colab L4（23 GB） | Colab A100-SXM4-40GB |
| 用时 | 48 分钟，每步 13.4 秒，显存峰值 15.5 GB | 2 小时 40 分钟，每步 46.9 秒，显存峰值 28.6 GB |
| checkpoint | 每 25 步一份完整状态存到 Google Drive，8/8 | 同左，8/8 |
| 输出 | 1k/2k/4k/8k × (test 1,000 + dev 200) | 同左 |

软件：torch 2.13.0、vllm 0.30.0、trl 1.18.0、transformers 5.23.0。

每个规模的 checkpoint 转成 bf16，用 vLLM 贪心解码生成，最多 200 token，关闭思考。生成结果用 [`scripts/import_generation_outputs.py`](../scripts/import_generation_outputs.py) 转成 GenerationResult v1.1：`finish_reason` 为 `length` 的保留原文、记为 `truncated`。参照系统：未训练学生在同一流程里生成；397B 老师的 test 广告由 [`scripts/generate_teacher_test.py`](../scripts/generate_teacher_test.py) 生成，设置与训练用的老师广告相同。

**与原方案的唯一差异**：长度上限从 2048 提高到 4096。训练集 rank 1543 的 prompt 有 2,307 个 token，test 最长的 1,968 个 token；原上限会让 OPD 的 vLLM 中途报错、让 SFT 截断样本。能放进 2048 的 prompt 不受影响。

## 7. 训练过程中的描述性统计

| 规模区间 | SFT loss | OPD loss | OPD 学生采样长度（token） |
|---|---:|---:|---:|
| 0–1k | 1.313 | 0.0765 | 36.9 |
| 1k–2k | 1.125 | 0.0694 | 37.2 |
| 2k–3k | 1.065 | 0.0682 | 37.6 |
| 3k–4k | 1.036 | 0.0669 | 37.5 |
| 4k–5k | 1.002 | 0.0662 | 37.9 |
| 5k–6k | 0.998 | 0.0656 | 37.7 |
| 6k–7k | 0.973 | 0.0645 | 38.2 |
| 7k–8k | 0.979 | 0.0645 | 37.8 |

每行是 25 步的平均，逐步记录在各 run 的 `training_log.jsonl`。SFT loss 是交叉熵，OPD loss 是 beta=0.5 的广义 JSD，两者不能直接比较。两条曲线都是前 2k 下降最快，没有发散。两种方法在 1k 时就把 test 输出长度从约 50 词压到老师的水平（约 26 词）。

## 8. 冒烟测试中学到的

2026-11-16 至 11-18，在 Mac（MPS）上用 32 个训练 prompt 和 4 个 dev 商品测试；OPD 老师先用本地 2B 模拟，后换成 Tinker 397B。这些试验放在仓库外，只用于指导设计。

- **第一步必须 warmup。** Adam 的第一步更新几乎只取梯度符号，每个参数都移动约一个学习率。学习率 1e-5 下只跑 1 步 SFT，4 条 dev 输出中 3 条变成空字符串；OPD 也出现同样的截断。
- **OPD 的学习率要比 SFT 小一个量级。** 1e-5 即使有 warmup，4 步内采样长度就从 54 降到 15 个 token，反向 KL 反而上升。1e-6（也是 TRL 蒸馏训练器的默认值）可以正常训练。
- **"每 token 平均 log-prob"会误导。** OPD 1e-6 训练 16 步后，397B 给 4 条 dev 输出的整句 log-prob 全部提高（如 −66.6 → −18.7），每 token 平均反而下降（−1.22 → −1.55）：句子变短后，最差的 3 个 token 占了扣分的 41–89%。
- **小规模 OPD 的典型毛病**：照抄商品标题；套用老师不认可的开头（"Get the perfect…"，"Get" 的 log-prob 为 −7.4）；写得太短。原因是在 `beta=1, loss_top_k=1` 下，loss 只能压低学生写错的词，看不到老师首选的 token；`beta=0.5` 的 top1 模式会把老师首选的 token 也纳入 loss。
- **SFT 的毛病**：编造信息（列出一串颜色，"four" 的 log-prob 为 −10.8）、"This/The X features…" 式开头、偶尔超过 35 词。

## 9. 工程经验

**TRL 和模型**

- SFT 关闭思考要在每条数据里写 `chat_template_kwargs`。TRL 会自动把 completion mask 转成 `labels`；这个版本不输出 `completion_mask`，直接用 `labels == -100` 表示不算 loss 的位置。
- **SFTTrainer 默认仍会打乱数据。** TRL 的 `shuffle_dataset=False` 只是不在训练前打乱数据集，transformers 的 Trainer 仍默认用 `RandomSampler`。必须设 `train_sampling_strategy="sequential"`，并在训练前检查 sampler，否则 1k/2k/4k/8k checkpoint 不再对应"只用前 N 个商品"。OPD 的 `ServerDistillationTrainer` 用 TRL 自己的 `RepeatSampler`，不受影响。
- `ServerDistillationTrainer` 在 `beta>0` 时要求 `loss_top_k=1`；它的 `VLLMClient` 不发送 API key，所以老师要通过本地代理访问。
- 先在本地 CPU 上用 TRL 自己的预处理核对 loss 范围：只覆盖老师广告和 `<|im_end|>\n`，prompt 部分与推理时逐字相同（包括空的思考块）。
- Qwen3.5 小模型用 Gated DeltaNet，Mac 上没有加速内核，很慢；正式训练全部在 Colab GPU 上。

**Tinker 老师代理**

- Tinker 的 `compute_logprobs` 只返回实际 token 的 log-prob；`sample()` 支持 `topk_prompt_logprobs`，top1 模式用它取老师首选的 token。学生不在 Tinker 上训练（Tinker 的训练只支持 LoRA）。
- 同一条序列重复打分约有 0.03 nats/token 的波动。
- 代理把完整序列（prompt 加回答）发给 Tinker，只请求回答位置的分数（`prompt_logprobs_last_n`）。原来按最后一次出现的 assistant 开头定位回答，学生采样里再出现对话开头时前面的位置就不会打分；改为第一次出现的位置，有缺口时整条重新打分并记日志。修复后所有 run 都没有触发兜底。

**Colab 和 Drive**

- **空闲回收**：Colab 只看 notebook 单元是否在执行。把训练放进后台进程后约 22 分钟就被回收。改为单元一直执行到训练结束，并在 Mac 上运行每 10 分钟检查一次的 watchdog：拉回已完成的 run，会话丢失时只重跑缺的，内核意外空闲时重启单元。连不上 Colab（例如 Mac 断网）只跳过这一轮，只有明确列出会话不存在才重新申请。
- **VM 磁盘不保留**：每个 run 结束立刻拉回输出和日志；正式训练每 25 步把完整状态（约 9 GB）存到 Drive。停 VM 前确认要保留的日志都在本地（SFT 选学习率时 `sft_lr5e-06` 这个 run 的 vLLM `dev.log` 因此丢了）。
- **Drive 限流**：rclone 默认共用的 client ID 经常撞上 `RATE_LIMIT_EXCEEDED`。上传全部放到后台，训练从不等 Drive，收尾时才等，且有时间上限。OPD 的 1k/2k/4k bf16 副本最终没传完，可以从 fp32 checkpoint 重新导出。下次可申请自己的 client ID。
- **续训会悄悄失效**：checkpoint 里的权重名是 `model.language_model.*`，Trainer 续训时对不上，用的是未训练的权重却不报错。比较"中断再续训"和"不中断"的 loss 才发现（相差 0.03–0.045）。改为续训时用 `from_pretrained` 加载权重，再让 Trainer 恢复优化器和步数，之后相差不超过 0.001。续训一定要用 loss 对照验证。
- **冒烟测试要覆盖续训和 Drive**：4 步训练，第 3 步后模拟崩溃、删掉本地 checkpoint、强制从 Drive 下载续训，再导出和生成。上面两个问题都是这样发现的。
- **代码哈希要在训练开始时记录**：OPD 选学习率时 `run_report.json` 在训练结束才算哈希，中途替换文件会记错版本。
- `colab exec` 不要从标准输入喂代码，后台运行时会挂住、之后某个时刻才执行；一律写成文件用 `-f` 执行。
- GPU 备选按时间而不是按失败次数：每种 GPU 最多等 30 分钟。

## 10. 用量和费用

| 阶段 | Colab | Tinker | 其他 |
|---|---|---|---|
| OPD 选学习率 | 20.8 CU（另有 5.2 CU 耗在两次被回收的会话） | 约 2,150 万 token，按实测单价共约 $15.5；每个 run 约 326 万 token、约 $2.4 | DeepSeek 2,792 次调用，约 $0.41 |
| SFT 选学习率 | 1.44 CU（L4，安装、小测试、3 个 run） | — | DeepSeek 1,200 次调用，约 $0.19 |
| 正式训练 | 90.5 CU（冒烟、等 Drive 时空转、两次训练） | 2,612 万 token，加冒烟约 2,680 万，约 $16 | 百炼 397B test 生成约 ¥1.2 |

参考单价：Tinker prefill 标价 $1.65/百万 token，冒烟时实际约 $0.72/百万（可能得益于前缀缓存）；按 $0.72/百万算，正式训练的 2,680 万 token 约 $19，上表的 $16 以 Tinker 账单为准；百炼输入 ¥1.2/百万、输出 ¥7.2/百万；Colab L4 1.94 CU/小时、A100 40GB 6.73 CU/小时。

## 11. 脚本

训练代码运行在 Colab GPU VM 上，依赖见 `pyproject.toml` 的可选组 `training`。编排脚本在 Mac 上运行，需要 `colab` CLI 已登录。

```text
scripts/
├── build_training_prompts.py   两种方法共用：冻结 train/dev/test prompt（rank 决定嵌套规模）
├── dev_generate.py             两种方法共用：在 VM 上对 dev 商品贪心生成（选学习率用）
├── import_generation_outputs.py 把 VM 上的原始输出转成 GenerationResult v1.1
├── generate_teacher_test.py    397B 老师在 test 上的参照输出
├── sft/
│   ├── build_sft_data.py       本地：冻结 prompt + 老师广告 → SFT 样本
│   ├── check_sft_local.py      本地 CPU：数据顺序与 OPD 相同、loss 只覆盖广告和结束符、sampler 按顺序取
│   ├── sft_train.py            VM：单个 SFT run（选学习率和正式训练共用）
│   └── lr_sweep/               SFT 选学习率的编排
├── opd/
│   ├── opd_train.py            VM：单个 OPD run（选学习率和正式训练共用）
│   ├── completion_logits_trainer.py 只对回答部分计算学生 logits，loss 和梯度与 TRL 原实现完全一致
│   ├── check_completion_logits.py   验证上面这一点（输出 EQUIVALENT）
│   ├── teacher_proxy.py        兼容 vLLM 接口的老师端点，转发到 Tinker；actual 模式给 beta=1，top1 模式给 beta<1
│   └── lr_sweep/               OPD 选学习率的编排
└── formal/                     两种方法共用的正式训练编排
```

**选学习率**（`scripts/{opd,sft}/lr_sweep/`，两边结构相同；SFT 版的文件名多带 `_sft`，`run_judge.sh` 两边同名，选择脚本是 `select_sft.py`）：

| 脚本 | 在哪运行 | 作用 |
|---|---|---|
| `watchdog.py` | Mac，后台 | 申请 GPU、上传代码；每 10 分钟拉回已完成的 run，会话被回收时只重跑缺的，全部完成后停 VM |
| `sweep_cell.py` | VM，notebook 单元 | 一直执行到所有 run 跑完，保证内核不被回收 |
| `vm_runner.py` | VM | 依次训练每个学习率并生成 dev 输出（OPD 版还启动 Tinker 代理）；SFT 版把 loss 非有限值的 run 标记为发散 |
| `prepare_eval.py` | 本地 | 给 dev 输出分配稳定的 `candidate_id`，生成 CandidatePair，按规则直接处理文本相同或为空的商品 |
| `run_judge.sh` | 本地 | 对一场比较调用 `scripts/evaluate_pairwise.py`（DeepSeek，pairwise-v0.2） |
| `select_from_pairwise.py` / `select_sft.py` | 本地 | 按第 5 节的规则计分并选择 |

**正式训练**（`scripts/formal/`）：

| 脚本 | 作用 |
|---|---|
| `watchdog_formal.py` | Mac：申请 GPU（SFT 用 L4、备选 A100；OPD 用 A100、备选 H100；每种最多等 30 分钟）、安装依赖、上传代码/数据/密钥、启动阻塞单元；每 10 分钟同步状态和输出，内核空闲或单元退出时重启（从最新 checkpoint 续训）；完成后等 Drive 上传、核对输出、停机 |
| `formal_cell.py` | 在 Colab 内核里阻塞运行 `run_formal.py` |
| `run_formal.py` | VM：建纯文本学生 →（OPD）启动老师代理 → 训练（失败重试，从最新 checkpoint 续训）→ 每个规模导出 bf16 → 生成 dev/test →（SFT）未训练学生的 test → 上传 |
| `drive_sync.py` | 训练回调：每次保存后后台 rclone 上传完整 checkpoint；写 `progress.json`；找最新的完整 checkpoint（本地没有就从 Drive 下载） |
| `gen_outputs.py` | vLLM 贪心生成（与 `dev_generate.py` 相同设置，`max_model_len` 4096） |
| `wait_uploads_cell.py` | 训练完成后让内核保持忙碌，直到所有上传结束（有时间上限） |
| `smoke.py` | 冒烟测试：4 步、模拟崩溃、删本地 checkpoint 强制从 Drive 续训、2 次导出、各 10 条生成 |

## 12. 复现

需要：`colab` CLI 已登录；rclone 远端 `gdrive`（`~/.config/rclone/rclone.conf`）；OPD 还需要 `.env` 里的 `TINKER_API_KEY`。密钥只以 0600 临时文件上传，Tinker key 读取后立即删除，日志不写会话 URL 和密钥。

```bash
PYTHONPATH=src .venv/bin/python scripts/build_training_prompts.py   # 冻结 prompt（哈希应与 manifest 一致）
```

```bash
python3 scripts/sft/build_sft_data.py                                # SFT 样本
```

```bash
PYTHONPATH=scripts/formal <trl-python> scripts/sft/check_sft_local.py   # 本地检查，需要 trl 1.18 + transformers 5.23，CPU 即可
```

选学习率（OPD 和 SFT）：

```bash
nohup caffeinate -i python3 scripts/opd/lr_sweep/watchdog.py --work-dir artifacts/train/opd_lr_sweep_rerun > /dev/null 2>&1 &
nohup caffeinate -i python3 scripts/sft/lr_sweep/watchdog_sft.py --work-dir artifacts/train/sft_lr_sweep_rerun > /dev/null 2>&1 &
```

```bash
# OPD：每个 beta 内 3 场，共 6 场。比较对写成 <runA>__vs__<runB>；run ID 必须按选择脚本的固定命名
W=artifacts/train/opd_lr_sweep_rerun
python3 scripts/opd/lr_sweep/prepare_eval.py --work-dir $W \
  beta1_lr5e-07__vs__beta1_lr1e-06 beta1_lr5e-07__vs__beta1_lr2e-06 beta1_lr1e-06__vs__beta1_lr2e-06 \
  beta0.5_lr5e-07__vs__beta0.5_lr1e-06 beta0.5_lr5e-07__vs__beta0.5_lr2e-06 beta0.5_lr1e-06__vs__beta0.5_lr2e-06
scripts/opd/lr_sweep/run_judge.sh $W beta1_lr5e-07__vs__beta1_lr1e-06 opd_sweep_dev_b1_lr5e7_vs_lr1e6
scripts/opd/lr_sweep/run_judge.sh $W beta1_lr5e-07__vs__beta1_lr2e-06 opd_sweep_dev_b1_lr5e7_vs_lr2e6
scripts/opd/lr_sweep/run_judge.sh $W beta1_lr1e-06__vs__beta1_lr2e-06 opd_sweep_dev_b1_lr1e6_vs_lr2e6
scripts/opd/lr_sweep/run_judge.sh $W beta0.5_lr5e-07__vs__beta0.5_lr1e-06 opd_sweep_dev_b05_lr5e7_vs_lr1e6
scripts/opd/lr_sweep/run_judge.sh $W beta0.5_lr5e-07__vs__beta0.5_lr2e-06 opd_sweep_dev_b05_lr5e7_vs_lr2e6
scripts/opd/lr_sweep/run_judge.sh $W beta0.5_lr1e-06__vs__beta0.5_lr2e-06 opd_sweep_dev_b05_lr1e6_vs_lr2e6
python3 scripts/opd/lr_sweep/select_from_pairwise.py --work-dir $W
# 选择脚本输出 final.pending（决赛比较对）和 final.judge_run_id；评审决赛后再运行一次
python3 scripts/opd/lr_sweep/prepare_eval.py --work-dir $W <final.pending>
scripts/opd/lr_sweep/run_judge.sh $W <final.pending> <final.judge_run_id>
python3 scripts/opd/lr_sweep/select_from_pairwise.py --work-dir $W

# SFT：3 场，没有决赛
W=artifacts/train/sft_lr_sweep_rerun
python3 scripts/sft/lr_sweep/prepare_eval_sft.py --work-dir $W \
  sft_lr5e-06__vs__sft_lr1e-05 sft_lr5e-06__vs__sft_lr2e-05 sft_lr1e-05__vs__sft_lr2e-05
scripts/sft/lr_sweep/run_judge.sh $W sft_lr5e-06__vs__sft_lr1e-05 sft_sweep_dev_lr5e6_vs_lr1e5
scripts/sft/lr_sweep/run_judge.sh $W sft_lr5e-06__vs__sft_lr2e-05 sft_sweep_dev_lr5e6_vs_lr2e5
scripts/sft/lr_sweep/run_judge.sh $W sft_lr1e-05__vs__sft_lr2e-05 sft_sweep_dev_lr1e5_vs_lr2e5
python3 scripts/sft/lr_sweep/select_sft.py --work-dir $W --base-dev artifacts/train/opd_lr_sweep_rerun/results/base_dev.jsonl
```

`select_sft.py` 需要未训练学生的 dev 输出（算护栏指标用）。默认路径 `artifacts/train/opd_lr_sweep_v1/runs/base/dev.jsonl` 只在原来的机器上有，所以要用 `--base-dev` 指向上面 OPD 重跑写出的 `base_dev.jsonl`。仓库里的 `results/training/opd_lr_sweep_v1/generations/base.jsonl` 格式不同，不能用在这里。每场比较的评审结果写到工作目录的 `eval/pairwise/<run ID>/`，选择脚本按固定的 run ID 去读，所以 run ID 不能自己起名。

正式训练：

```bash
python3 scripts/formal/smoke.py --method sft
```

```bash
nohup caffeinate -i python3 scripts/formal/watchdog_formal.py --method sft > /dev/null 2>&1 &
```

```bash
nohup caffeinate -i python3 scripts/formal/watchdog_formal.py --method opd > /dev/null 2>&1 &
```

**照原样运行这几条命令不会重新训练，而是接着原来的运行跑，并改写原记录。** `watchdog_formal.py` 在 `METHODS` 里写死了 run 名（`sft_formal_v1`、`opd_formal_v1`）和 Drive 目录（`--drive-root gdrive:adgenius_checkpoints/{sft,opd}_formal_v1`），`run_formal.py` 遇到本地或 Drive 上已有输出的阶段会直接跳过。照原样运行，会从原来的 checkpoint 续训，并写进原来的 `artifacts/train/<run>/`。要真正重跑，改掉 `METHODS` 里的 `name` 和 `--drive-root`（或把旧的 Drive 目录移走），并传一个新的 `--work-dir`。`smoke.py` 写到 `gdrive:adgenius_checkpoints/_smoke/<method>`，虽然文档字符串说会删除，实际不会删，检查完要手动删掉这个目录。

VM 的状态、日志和输出同步到 `artifacts/train/<run>/`（不进 Git）。Drive 上的位置是 `gdrive:adgenius_checkpoints/<run>/{full/step_NNNN, weights_bf16/scale_*, outputs, logs}`。

训练采样有随机性，重跑的模型输出不会与原实验逐字相同；原实验的结果以 `results/training/` 中的文件为准。

## 13. 仓库代码与实际运行版本的差异

每次实际运行的代码保存在本地 `artifacts/train/<run>/code/`（不进 Git），文件哈希记录在各 run 的 `manifest.json`。仓库里的版本只改了路径、命令行参数和不影响结果的编排；改动后重新处理选学习率的实验数据，得到的比较对和 `selection.json` 与 `results/` 中的完全相同。

**正式训练**：训练代码与运行时逐字节相同（`opd_train.py` 开头的注释里仍是旧文档名 `docs/sft_opd_experiment_plan.md`，为保持哈希一致没有改）。编排有两处不同：运行时 bf16 权重的上传是同步的（SFT 和 OPD 各有几个规模因此卡了最长 1 小时），这里改为后台上传、收尾时由 `wait_uploads_cell.py` 补传（同步上传的那版 `run_formal.py` 没有保存下来：manifest 的 `ran_sha256` 里记的 `run_formal.py` 哈希 `ec6164…` 就是仓库里后台上传的版本）；运行时所有文件在一个目录里，这里改为从仓库各处读取（`watchdog_formal.py` 的 `source()`）。

**选学习率**：

| 脚本 | 改动 |
|---|---|
| `opd_train.py` | 在训练开始前记录代码和数据哈希 |
| `teacher_proxy.py` | `.env` 路径改为相对仓库；`tinker`、`transformers` 延迟导入（第 9 节回答定位的修复在运行的版本里就已经有了） |
| 两个 `watchdog` | 工作目录、prompt/数据目录、会话名、GPU 和学习率改为参数；从多个目录收集上传文件；连不上 Colab 时跳过检查 |
| `prepare_eval.py`、`select_from_pairwise.py`、`select_sft.py`、`run_judge.sh` | 工作目录（`select_sft.py` 是未训练学生 dev 输出的路径）改为参数；`run_judge.sh` 改为按脚本位置定位仓库根目录 |
| `build_sft_data.py`、`check_sft_local.py` | 输入输出路径改为参数 |
| `build_training_prompts.py` | 新增：当时 prompt 是临时生成的，这个脚本按原哈希重建 |
| 其余（`completion_logits_trainer.py`、`check_completion_logits.py`、`dev_generate.py`、`vm_runner*.py`、`sweep_cell*.py`、`prepare_eval_sft.py`） | 无改动 |

正式训练之后，`opd_train.py` 和 `sft_train.py` 又更新为正式训练运行的版本：每 25 步存完整 checkpoint、长度上限 4096、续训时用 `from_pretrained` 加载、通过 `drive_sync.py` 上传。在 1k 的选学习率训练里这些改动不改变 loss 和输出（前 1k 个样本和所有 dev prompt 都短于 2048 token），但 SFT 现在每 25 步会多存一份约 9 GB 的 checkpoint（OPD 选学习率的版本本来就在最后一步存一份）。只有本地 `artifacts/train/{opd,sft}_lr_sweep_v1/code/` 与运行时逐字节相同；提交 `7b9ccde` 中的版本早于正式训练的更新，但并不完全相同。

## 14. 局限

- 结论只适用于这个老师、这个评委和这个任务。
- 数据规模曲线是单遍训练过程中各 checkpoint 的表现，不是每个规模各自训练到收敛的表现。
- 两种方法都只跑了 1 个种子，没有评估训练随机性。
- 两种方法选出的学习率都在网格边缘（第 5 节）。
- 原计划的人工盲评和用 397B 逐 token 分析代表性样本，本轮都没做。
