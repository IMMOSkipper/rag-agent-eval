"""检索与拒答指标，全部以chunk_id集合为单位"""

def hit_at_k(got, gold, k):
    """top-k中命中任意一个gold即算1"""
    return 1.0 if set(gold) & set(got[:k]) else 0.0

def mrr_at_k(got, gold, k=10):
    """第一个命中位置倒数的均值基础值"""
    gold = set(gold)
    for rank, cid in enumerate(got[:k], start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0

def coverage_at_k(got, gold, k):
    """top-k覆盖了多少比例的正确段落，用于多跳题"""
    gold = set(gold)
    if not gold:
        return 0.0
    return len(gold & set(got[:k])) / len(gold)

def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0

