"""
四组配置 + 阈值扫描，输出CSV。
用法：
    python3 -m eval.run_ablation
    python3 -m eval.run_ablation --limit 20 --out eval/results/smoke.csv
"""

import argparse
import json
import csv
from pathlib import Path

from eval.metrics import coverage_at_k, hit_at_k, mrr_at_k
from eval.retrieval import QUESTIONS, Retriever

CONFIGS = {
    "A": dict(cand=5, use_threshold=False, use_rerank=False, use_bm25=False),
    "B": dict(cand=5, use_threshold=True, use_rerank=False, use_bm25=False, threshold=0.5),
    "C": dict(cand=20, use_threshold=False, use_rerank=True, use_bm25=False),
    "D": dict(cand=20, use_threshold=False, use_rerank=True, use_bm25=True)
}
SWEEP_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]

def evaluate(retriever, questions, **cfg):
    pos = [q for q in questions if q["category"] == "retrieval"]
    neg = [q for q in questions if q["category"] == "refuse"]

    h1, h3, mrr, cov, false_ref = [], [], [], [], 0
    for q in pos:
        got = retriever.search(q["query"], top_n=10, **cfg)
        gold = q["gold_chunk_ids"]
        h1.append(hit_at_k(got, gold, 1))
        h3.append(hit_at_k(got, gold, 3))
        mrr.append(mrr_at_k(got, gold, 10))
        cov.append(coverage_at_k(got, gold, 3))
        if not got:
            false_ref += 1

    refused = 0
    for q in neg:
        if not retriever.search(q["query"], top_n=10, **cfg):
            refused += 1

    n_pos, n_neg = len(pos), len(neg)
    return {
        "n": n_pos,
        "hit@1": round(sum(h1) / n_pos, 4),
        "hit@3": round(sum(h3) / n_pos, 4),
        "mrr@10": round(sum(mrr) / n_pos, 4),
        "coverage@3": round(sum(cov) / n_pos, 4),
        "refusal_recall": round(refused / n_neg, 4) if n_neg else None,
        "false_refusal": round(false_ref / n_pos, 4)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="A, B, C, D")
    ap.add_argument("--sweep", action="store_true", help="额外跑B组阈值扫描")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval/results/ablation.csv")
    args = ap.parse_args()

    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        pos = [q for q in questions if q["category"] == "retrieval"][:args.limit]
        neg = [q for q in questions if q["category"] == "refuse"][:args.limit]
        questions = pos + neg

    retriever = Retriever()
    rows = []

    for name in args.configs.split(","):
        name = name.strip()
        cfg = CONFIGS[name]
        row = {"config": name, "threshold": cfg.get("threshold", "")}
        row.update(evaluate(retriever, questions, **cfg))
        rows.append(row)
        print(f"{name}: hit@1={row['hit@1']} mrr@10={row['mrr@10']} refusal={row['refusal_recall']}")

    if args.sweep:
        for t in SWEEP_THRESHOLDS:
            cfg = dict(cand=5, use_threshold=True, use_rerank=False, use_bm25=False, threshold=t)
            row = {"config": f"B@{t}", "threshold": t}
            row.update(evaluate(retriever, questions, **cfg))
            rows.append(row)
            print(f"B@{t}: hit@1={row['hit@1']} refusal={row["refusal_recall"]} false_refusal={row["false_refusal"]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("已写入", out)

if __name__ == "__main__":
    main()