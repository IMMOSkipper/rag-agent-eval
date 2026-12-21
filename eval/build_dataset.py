"""
从RGB公开集抽样生成评测集。

RGB原始数据是JSONL，每行一条记录，字段：
  id(int), query(str), answer(list[str]), positive(list[str]), negative(list[str])

1、流式解析JSONL（文件不是JSON数组，不能整体json.load）
2、段落去重建库，chunk_id = sha1(规范化文本)，与顺序无关，可复跑
3、抽样120题：100检索+20拒答，拒答题“按构造”挑选：先建库，再只接受正例确定不在库里的题
4、双向泄漏检查：候选的正例不能撞库；候选的负例也不能撞已选拒答题的正例
"""

import hashlib
import json
import random
from pathlib import Path

RAW = Path("eval/data/rgb/zh_refine.json")
OUT_CORPUS = Path("eval/data/corpus_v2.jsonl")
OUT_QUSTIONS = Path("eval/data/questions_v2.jsonl")
SEED = 42
N_RETRIEVAL = 100
N_REFUSE = 20

def load_records(path):
    """流式解析JSONL，兼容段落内部含换行的情况。"""
    dec = json.JSONDecoder()
    raw = path.read_text(encoding="utf-8")
    i, n = 0, len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        obj, end = dec.raw_decode(raw, i)
        yield obj
        i = end

def norm(text):
    """折叠空白，避免同一段落因空格差异逃过去重与泄漏检查"""
    return " ".join(text.split())

def cid(text):
    return hashlib.sha1(norm(text).encode("utf-8")).hexdigest()

def flatten_answers(answer):
    """把answer统一成非空list[str]，兼容[str]、[[str, ...]]两种格式。"""
    out = []
    for item in answer or []:
        items = item if isinstance(item, list) else [item]
        for x in items:
            s = str(x).strip()
            if s:
                out.append(s)
    return out

def main():
    records = list(load_records(RAW))
    rng = random.Random(SEED)
    rng.shuffle(records)

    retrieval = records[:N_RETRIEVAL]
    rest = records[N_RETRIEVAL:]

    # 语料库 = 检索题 positive + 全部题 negative，拒答题positive不进库
    # 1. 先由检索题建立语料库
    corpus = {}
    for r in retrieval:
        for t in r["positive"] + r["negative"]:
            corpus.setdefault(cid(t), t)

    # 2. 从剩余题目中挑选合格的拒答题
    refuse, skipped = [], []
    refuse_pos_ids = set()
    for r in rest:
        if len(refuse) >= N_REFUSE:
            break
        pos_ids = {cid(t) for t in r["positive"]}
        neg_ids = {cid(t) for t in r["negative"]}
        # 正例撞库 -> 库里能查到答案，不能做拒答题
        # 负例撞已选拒答题正例 -> 入库后会让那条拒答题变成可回答
        if pos_ids & corpus.keys() or neg_ids & refuse_pos_ids:
            skipped.append(r["id"])
            continue
        refuse.append(r)
        refuse_pos_ids |= pos_ids
        for r in refuse:
            for t in r["negative"]:
                corpus.setdefault(cid(t), t)

    if len(refuse) < N_REFUSE:
        raise SystemExit(f"合格拒答题不足：{len(refuse)}/{N_REFUSE}，已跳过 {len(skipped)} 条")

    # 3. 终检：任何拒答题的正例都不允许出现在库里
    for r in refuse:
        leaked = [cid(t) for t in r["positive"] if cid(t) in corpus]
        if leaked:
            raise SystemExit(f"拒答题 {r['id']} 仍泄露：{leaked}")

    # 4. 弱检查：拒答题的答案是否出现在语料中（短答案常误命中，仅记录不删除）
    corpus_texts = list(corpus.values())
    lexical_hits = {}
    # warn = []
    for r in refuse:
        hits = [a for a in flatten_answers(r["answer"]) if any(a in t for t in corpus_texts)]
        if hits:
            lexical_hits[r["id"]] = hits
            # warn.append({"id": r["id"], "answer": hits})

    # 5. 写语料库
    with OUT_CORPUS.open("w", encoding="utf-8") as f:
        for cid_, text in corpus.items():
            f.write(json.dumps({"chunk_id": cid_, "text": text}, ensure_ascii=False) + "\n")

    # 写题集
    with OUT_QUSTIONS.open("w", encoding="utf-8") as f:
        for r in retrieval:
            answers = flatten_answers(r["answer"])
            gold = [cid(t) for t in r["positive"] if any(a in t for a in answers)]
            gold = gold or [cid(t) for t in r["positive"]]
            f.write(json.dumps({
                "id": r["id"], "query": r["query"], "answer": answers,
                "category": "retrieval", "refusal_expected": False, "gold_chunk_ids": gold
            }, ensure_ascii=False) + "\n")
        for r in refuse:
            f.write(json.dumps({
                "id": r["id"], "query": r["query"], "answer": flatten_answers(r["answer"]),
                "category": "refuse", "refusal_expected": True, "gold_chunk_ids": [],
                "lexical_answer_hits": lexical_hits.get(r["id"], [])
            }, ensure_ascii=False) + "\n")
    
    print(f"语料段落：{len(corpus)} -> {OUT_CORPUS}")
    print(f"题集：检索 {len(retrieval)} + 拒答 {len(refuse)} -> {OUT_QUSTIONS}")
    print(f"因正例撞库/负例冲突跳过：{len(skipped)} 条")
    print(f"拒答题中含短答案误命中：{len(lexical_hits)}/{len(refuse)}（评测时按有无干扰分组统计）")
    # if warn:
    #     print(f"[warn] {len(warn)} 条拒答题的答案串出现在语料中，建议人工看一眼：")
    #     for w in warn[:5]:
    #         print("   ", w)
    # else:
    #     print("弱检查通过：拒答题的答案串未出现在语料中")

if __name__ == "__main__":
    main()