"""评测用检索器，一份索引上跑四种配置。用法：python3 -m eval.retrieval"""

import json
from pathlib import Path

import jieba
import numpy as np
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from app.config import settings
from app.models import get_embeddings, get_reranker

DB_DIR = "eval/chroma"
COLLECTION = "rgb_eval"
CORPUS = Path("eval/data/corpus_v2.jsonl")
QUESTIONS = Path("eval/data/questions_v2.jsonl")
RRF_K = 60

def tokenize(text):
    return [t for t in jieba.lcut(text) if t.strip()]

class Retriever:
    def __init__(self):
        rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.texts = {r["chunk_id"]: r["text"] for r in rows}
        self.ids = list(self.texts)

        self.db = Chroma(
            collection_name=COLLECTION,
            persist_directory=DB_DIR,
            embedding_function=get_embeddings(),
            collection_metadata={"hnsw:space": "cosine"}
        )
        self._bm25 = None
        self._reranker = None

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Okapi([tokenize(self.texts[i]) for i in self.ids])
        return self._bm25

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker()
        return self._reranker

    def vector_search(self, query, k):
        pairs = self.db.similarity_search_with_score(query, k=k)
        return [(d.metadata["chunk_id"], float(s)) for d, s in pairs]

    def bm25_search(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def search(self, query, cand=20, use_threshold=False, use_rerank=False, 
            use_bm25=False, top_n=10, threshold=None):
        if threshold is None:
            threshold = settings.threshold
        vec = self.vector_search(query, cand)
        if use_bm25:
            fused = {}
            for rank, (cid, _) in enumerate(vec, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            for rank, (cid, _) in enumerate(self.bm25_search(query, cand), start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            cands = [cid for cid, _ in sorted(fused.items(), key=lambda x: -x[1])]
        else:
            cands = [cid for cid, _ in vec]

        if use_threshold:
            keep = {cid for cid, dist in vec if dist <= threshold}
            cands = [cid for cid in cands if cid in keep]

        if not cands:
            return []

        if use_rerank:
            pairs = [(query, self.texts[cid]) for cid in cands]
            scores = self.reranker.predict(pairs, batch_size=16)
            order = np.argsort(scores)[::-1][:top_n]
            return [cands[i] for i in order]

        return cands[:top_n]

if __name__ == "__main__":
    qs = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    r = Retriever()
    for q in [x for x in qs if x["category"] == "retrieval"][:3]:
        got = r.search(q["query"], cand=5, top_n=3)
        gold = set(q["gold_chunk_ids"])
        print(f"{q["query"][:36]:38s} hit={bool(gold & set(got))} n_gold={len(gold)}")

            
               
               



