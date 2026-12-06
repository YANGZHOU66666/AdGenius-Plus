# 数据

[English](data.md) | **简体中文**

本文讲实验用的商品数据从哪来、怎么分成互不重叠的几个集合、每个集合怎么生产，以及各种 ID 怎么关联。每个目录里有哪些文件见 [data/README.md](../data/README.md)；精确的数量、参数和哈希以各目录的 `manifest.json` 为准。gold 校准集上的广告、pair 和人工标签属于评测，见[评测](evaluation.zh-CN.md)第 2–3 节。

## 1. 来源

商品资料来自 Amazon Reviews 2023（Hou et al., 2024）的 Office Products 元数据，共 710,503 件商品。只用商品元数据（标题、类别、卖点、描述、详细参数等），不用用户评论。原始文件 `meta_Office_Products.jsonl.gz` 不进 Git，放在仓库外，划分 manifest 记录了它的 SHA-256。这部分数据属于第三方，不在本项目的许可证范围内，见 [LICENSE-DATA.md](../LICENSE-DATA.md)。

## 2. 四个集合

| 集合 | 数量 | 用途 | 位置 |
|---|---:|---|---|
| gold | 100 | 人工标注、制定 rubric 规则、校准评委和老师试点 | `data/eval/gold/` |
| test | 1,000 | 只在最后评测一次 | `data/eval/test/` |
| train | 8,000 | 训练；前 1k/2k/4k/8k 行是四个嵌套的数据规模 | `data/train/v1/` |
| dev | 200 | 选学习率 | `data/train/v1/` |

四个集合互不重叠。gold 用于人工标注、制定 rubric 规则、选择评委，以及选定老师设置的老师试点（[训练](training.zh-CN.md)第 2 节）；test 只在最后评测一次，不参与 prompt 调整、评委选择或学习率选择。gold 和 test 都不参与学生训练和学习率选择。

```mermaid
flowchart LR
  R[原始元数据<br/>710503 件] --> S[按内容分组<br/>固定划分]
  S --> G[gold 100]
  S --> T[test 1000]
  S --> P[训练池 709403]
  P --> F[去重、过滤]
  F --> D[dev 200]
  F --> TR[train 8000]
  TR --> TA[397B 老师广告]
  D --> TA
```

## 3. 第一步：固定划分

入口：[scripts/build_data_split.py](../scripts/build_data_split.py)，输出 `data/splits/v1/`、`data/processed/v1/` 和本地训练池。

1. 读取原始文件，要求 `parent_asin` 非空且唯一。
2. 按内容分组：对 `main_category`、`title`、`average_rating`、`rating_number`、`features`、`description`、`price`、`store`、`categories`、`details` 的规范 JSON 计算哈希，这些字段完全相同的商品归为一组，不会分到不同集合。
3. 用 seed 20261028 对内容组做确定性排序，先取足 100 件 gold，再取足 1,000 件 test，其余进入训练池（709,403 件）。
4. 写出 gold 和 test 的归属索引（`gold.jsonl`、`test.jsonl`，记录 ASIN 和原始文件中从 1 开始的行号），以及两者的原始商品对象（`data/processed/v1/`）。训练池索引约 208 MB，只在本地 `artifacts/cache/office_products/train_pool.jsonl`。

这样能保证字段完全相同的重复商品不会跨集合，但**不是**语义去重，也不隔离同一品牌或同一产品家族。原始资料里没有可靠的产品家族字段。另外，分组用的字段和发给模型的字段（第 4 节）不一样：两件商品如果只有价格或评分等不同，会分在不同的组，但模型看到的文本相同。按渲染后的文本检查，没有发现这样的跨集合重复。

划分脚本会写固定路径，没有覆盖保护。检查重建时，用 `--repo-root` 指定一个新的空目录，再与冻结文件比较。冻结的划分 manifest 里有一段手工加的 `cache_provenance`，重建出的 manifest 在这里会不同。

## 4. 商品格式：ProductItem

所有集合的商品都存成 ProductItem（[schema](../metadata/schemas/product_item.schema.json)），一行一件，恰好三个字段：

| 字段 | 含义 |
|---|---|
| `product_id` | 项目内 ID：`gold_product_000000`、`test_product_000000`、`train_product_000000` 起 |
| `source_id` | 原始 `parent_asin` |
| `product_info` | 原始记录去掉 `parent_asin` 后的全部字段，原样保留，不清洗、不补齐 |

gold 和 test 按 `data/processed/v1/` 中的行序从 0 编号。train 和 dev 沿用训练池索引里的 ID（按原始文件中的顺序分配），所以两个文件内都不从 0 连续编号，dev 也没有单独的前缀，例如 dev 第一行是 `train_product_196397`。

**完整保存和发给模型是两回事。** 生成、人工标注和 rubric 评委看到的商品资料，都由同一个函数 [`render_product_information`](../src/adgenius/shared/product.py) 渲染成文本：商品名、类别、features、description 和筛选后的 details。不发价格、评分、图片、视频、店铺、`main_category` 和 `bought_together`；details 中的厂家、型号、零件号、排名、上架日期和停产状态这 6 个键也不发。

## 5. test 集

入口：[scripts/build_test_products.py](../scripts/build_test_products.py)，输出 `data/eval/test/product_items.jsonl`（1,000 件）和 `manifest.json`。

- 脚本核对输入文件哈希和行序与划分 manifest 一致，再检查 ProductItem 格式、ID 唯一、取值未被改动，以及与 gold、train、dev 没有共同的 ASIN 或内容组。
- test 是固定集合，**不做任何过滤**。其中 182 件既没有卖点也没有描述，训练集的过滤会去掉这类商品，所以 test 与训练数据之间有这一点分布差异。
- 已存在时拒绝覆盖。`--force` 会在原位置重建：商品文件逐字节相同，但 manifest 记录的是当前提交（`code.git_commit`），所以会变。要在不动冻结文件的情况下核对重建，把 `data/processed/v1/`、`data/splits/v1/`、`data/train/v1/` 和 `metadata/schemas/` 复制到一个新目录，再用 `--root` 指向它。

## 6. 训练集和 dev 集

入口：[scripts/build_train_split.py](../scripts/build_train_split.py)，输出 `data/train/v1/`。

1. 读取本地训练池索引，并从仓库外的原始 gzip 文件（`--source`）取出商品资料。每个内容组只取 ID 最小的一件，再按 `sha256("20261123:" + group_id)` 排序。
2. 按顺序逐件检查，去掉：没有标题的；卖点和描述都为空的；渲染后的商品资料超过 6,000 字符的。共检查 10,127 件：1,917 件卖点和描述都为空，10 件超长，没有缺标题的。
3. 前 200 件合格商品作为 dev，之后 8,000 件作为 train。**train 的行序就是 rank**，前 1k、2k、4k、8k 行构成嵌套的数据规模，每一档都包含前一档。
4. 写出两份 ProductItem、`split_index.jsonl`（每件商品的集合、rank、内容组和原始行号）和 manifest，并重新核对：数量、哈希、dev 与 train 之间没有重复的商品、ASIN 或内容组、与 gold/test 没有交集、rank 连续。

已存在时拒绝覆盖。`--force` 会在原位置重建：数据文件逐字节相同，但 manifest 记录的是当前提交（`code.git_commit`），所以会变。核对重建时用 `--output-dir` 写到新目录。如果训练池是用 `build_data_split.py --repo-root <新目录>` 重建的，要用 `--train-pool <新目录>/artifacts/cache/office_products/train_pool.jsonl` 指向它。

## 7. 老师广告

入口：[scripts/generate_teacher_data.py](../scripts/generate_teacher_data.py)，输出 `data/train/v1/teacher_qwen397b_{train,dev}.jsonl` 和 `teacher_qwen397b.manifest.json`。

- 老师是 Qwen3.5-397B-A17B（`configs/models.toml` 中的 `qwen397b`，阿里云百炼），关闭思考，temperature 1.0，top_p 1.0，最多 512 输出 token，每件商品 1 条。系统提示与 gold 冻结的生成 prompt 相同，启动时校验哈希。
- train 的 8,000 条是 SFT 的训练目标，dev 的 200 条只作参照（没有在上面算 loss）。OPD 不用这些广告，而是实时请老师打分，见[训练](training.zh-CN.md)。
- 每次尝试写入本地 `artifacts/generation/train_v1/<集合>/`，中断后重跑会跳过已成功的商品。一个集合全部成功后，才按商品顺序冻结到 `data/train/v1/`，每条都按 GenerationResult schema 校验。

**不要照原样跑全量命令。** 它默认调用付费的 397B API，每个集合跑完后会直接覆盖冻结的 `data/train/v1/teacher_qwen397b_*` 文件和 manifest，不会询问。用 mock 模型做冒烟测试，不会在 `data/` 下写任何东西：

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_teacher_data.py --model mock --limit 5 --run-dir /tmp/teacher_smoke
```

新的全量运行应写到别处。`--data-dir` 既是读商品的位置，也是冻结广告的位置，所以先把 `train_products.jsonl` 和 `dev_products.jsonl` 复制到一个新目录，再运行 `generate_teacher_data.py --workers 8 --data-dir <新目录> --run-dir <另一个新目录>`；中断后用同一条命令续跑。

## 8. ID 怎么关联

| ID | 代表什么 |
|---|---|
| `source_id` | 原始 ASIN；ProductItem 和训练池索引都保留它 |
| `product_id` | 项目内商品 ID。注意：`data/splits/v1/` 的 gold/test 索引里存的是原始 ASIN，要和 ProductItem 的 `source_id` 关联，不能直接按 `product_id` 关联 |
| `candidate_id` | 一条具体的生成广告，由生成 `run_id`、`product_id` 和采样序号派生 |
| `run_id` | 一次生成运行；模型、prompt 和参数记在对应 manifest |
| `pair_id` | 一对固定的候选广告 |
| `item_id` | rubric 样本中的展示编号 `rubric_item_NNN`，只在样本内使用；rubric 标签按 `candidate_id` 关联 |
| `judge_run_id` | 一次评委运行，对应 `results/` 下的一个目录 |
| `trace_id` | 一次 API 调用，用来在本地调用日志中查原始请求和返回 |
| 系统名 | test 评测中的短名（`base`、`sft_1k` … `teacher_397b`），在 BT 设计文件中映射到生成文件 |

典型回溯：评委结果 → `pair_id` → 两个 `candidate_id` → 生成文件和 `product_id` → ProductItem 的 `source_id` → 原始商品和行号。

## 9. 哪些能重建

| 环节 | 能否重建 | 条件 |
|---|---|---|
| 原始资料 → 划分和训练池 | 能，确定性 | 需要哈希一致的原始文件、seed 20261028；在新目录输出 |
| 原始商品 → gold ProductItem | 不能用脚本 | 没有独立的转换脚本；规则见第 4 节，直接使用冻结文件 |
| 原始商品 → test ProductItem | 能，逐字节相同（manifest 的提交字段会变） | `build_test_products.py --root <副本目录>`（第 5 节） |
| 训练池 → train 和 dev | 能，逐字节相同（manifest 的提交字段会变） | 需要本地训练池索引和原始 gzip 文件；`build_train_split.py --output-dir <新目录>` |
| 商品 → 老师广告 | 不能逐字复现 | 外部模型、temperature 1.0；以冻结文件为准 |

评测数据（广告、pair、标签、评委结果）能否重建见[评测](evaluation.zh-CN.md)第 10 节。

不调用 API 的数据校验：

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_gold_data.py
```

它核对 gold 文件的哈希和 schema、400 条广告的身份与覆盖、pair 抽样和人工标签映射、rubric 样本按 seed 重抽后是否一致，并重算评委校准统计。它不检查 test 评测，也不审计完整的原始数据和训练池。

## 10. 只在本地的文件

| 路径 | 内容 |
|---|---|
| 仓库外 `../data/raw/amazon_reviews_2023/meta_categories/meta_Office_Products.jsonl.gz` | 原始元数据 |
| `artifacts/cache/office_products/train_pool.jsonl` | 709,403 件的训练池索引，约 208 MB |
| `artifacts/generation/<运行>/` | 生成运行的快照和完整调用日志，包括失败和重试 |
| `deprecated/` | 退役的数据、原始人工标签和复核记录、旧文档；不进 Git |

几个冻结的 manifest 里有指向 `deprecated/` 的溯源路径，这些路径只在本地存在。
