# 评测数据说明

## 来源与许可

- 数据集：[RGB (RAG Benchmark)](https://github.com/chen700564/RGB)，使用其中的 `data/zh_refine.json`
- 许可：**CC BY-NC-SA 4.0**，仅限非商业用途，转载需署名并以相同许可共享
- 原始数据不收录进仓库（`eval/data/rgb/` 已在 `.gitignore` 中），本目录只保留抽样产物

## 抽样参数

| 项 | 值 |
|---|---|
| 随机种子 | 42（`eval/build_dataset.py` 的 `SEED`） |
| 可答题 | 100 道（`zh_refine`） |
| 不可答题 | 20 道 |
| 语料库规模 | 2795 个段落 |
| `chunk_id` | `sha1(空白规范化后的段落文本)` |

不可答题的筛选是**按构造保证无泄漏**的：先由 100 道可答题的正负例建库，再逐条挑选正例不在库内的候选；同时要求候选的负例不与已选拒答题的正例冲突，避免后选的题把先选题的答案带进库。

## 产物

| 文件 | 字段 |
|---|---|
| `corpus_v2.jsonl` | `chunk_id`、`text` |
| `questions_v2.jsonl` | `id`、`query`、`answer`、`category`、`refusal_expected`、`gold_chunk_ids`；拒答题额外含 `lexical_answer_hits` |

`gold_chunk_ids` 只包含**文本中确实包含答案**的正例段落，筛空时回退为全部正例——避免"主题相关但不含答案"的段落把指标抬高。

## 复现

```bash
mkdir -p eval/data/rgb
curl -L -o eval/data/rgb/zh_refine.json \
  https://raw.githubusercontent.com/chen700564/RGB/master/data/zh_refine.json

python3 eval/build_dataset.py
python3 -m eval.index
python3 -m eval.run_ablation --sweep --out eval/results/ablation.csv
```

`zh_refine.json` 约 3.8MB，是 JSONL 格式（每行一条记录），不是 JSON 数组。

## 已知问题

- `answer` 字段混用 `list[str]` 与 `list[list[str]]`，已由 `flatten_answers()` 统一为去空的 `list[str]`。过滤空串是必要的：空串是任意字符串的子串，会让"答案是否出现在段落中"恒为真，gold 标签随之失效。
- 答案普遍很短（多为 1 到 3 个字），无法支撑生成侧的 `answer_correctness` 评估；后续做生成评测时应改用 gold 段落中含答案的原句作为参考。
- 20 道拒答题中有 7 道的答案串在语料里出现过（地名、人名、日期等），属短答案误命中，不是段落泄漏；做生成评测时需单独标注，避免被误当成有效拒答样本。
