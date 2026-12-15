import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import threading
from langchain_chroma import Chroma
from app.models import get_embeddings, get_reranker
from app.config import settings

DB_DIR = "chroma_db"
THRESHOLD = settings.threshold

_vectorstore = None
_vectorstore_lock = threading.Lock()

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        with _vectorstore_lock:
            if _vectorstore is None:
                _vectorstore = Chroma(
                    persist_directory=DB_DIR,
                    embedding_function=get_embeddings(),
                    collection_metadata={"hnsw:space": "cosine"}
                )
    return _vectorstore


def get_relevant_docs(query: str, top_k: int = 3, use_rerank: bool = True, source_file: str = None) -> list:
    """检索相关文档并拼接成上下文"""
    # 构建检索的 filter 条件
    search_kwargs = {"k": 5}
    if source_file:
        search_kwargs["filter"] = {"source": source_file}

    # 【阶段一：向量粗排】先多召回一些（Top 5），保证召回率
    db = get_vectorstore()
    docs_with_score = db.similarity_search_with_score(query, **search_kwargs)

    valid_docs = []
    for doc, score in docs_with_score:
        if score <= THRESHOLD:
            valid_docs.append(doc)

    if not valid_docs:
        return []

    # 【阶段二：Rerank精排】使用交叉编码器重新打分
    if use_rerank and len(valid_docs) > 1:
        print("🎯 正在进行 Rerank 重排...")
        reranker = get_reranker()
        # 构建 问题-文档 对
        pairs = [[query, doc.page_content] for doc in valid_docs]
        # 计算交叉匹配得分
        scores = reranker.predict(pairs)

        # 把文档和得分绑在一起，按得分降序排序
        doc_score_pairs = list(zip(valid_docs, scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)

        # 截取最终要送给大模型的Top K
        final_docs = [pair for pair, _ in doc_score_pairs[:top_k]]
    else:
        final_docs = valid_docs[:top_k]

    return final_docs

def get_relevant_context(query: str, top_k: int = 3, use_rerank: bool = True, source_file: str = None) -> str:
    docs = get_relevant_docs(query, top_k=top_k, use_rerank=use_rerank, source_file=source_file)
    print(f"✅️ 最终命中 {len(docs)} 个块进入 Prompt")
    if not docs:
        return ""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)