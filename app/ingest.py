import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from celery.exceptions import SoftTimeLimitExceeded
from app.celery_app import celery_app
from app.models import get_embeddings
import redis
from app.config import settings

r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

DB_DIR = "chroma_db" # 向量库保存的本地目录

def load_and_chunk(file_path: str):
    """核心逻辑：加载并切块"""
    if not os.path.exists(file_path):
        print(f"❌️ 找不到文件：{file_path}，请检查路径！")
        return

    print(f"📄 正在加载文档：{file_path} ...")
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    print(f"✅️ 文档加载成功，共有 {len(documents)} 页/节")

    # 设置分块策略（这是 RAG 的第一个坑，我们先采用固定长度+重叠窗口）
    # chunk_size：每块的字符数，chunk_overlap：相邻块之间的重叠字符数
    # 【修改】放弃硬编码 tiktoken，改用字符近似，但严格控制尺寸
    # 中文场景下，一个中文字符 ≈ 一个 token，为了不超过512token上限，作出以下修改
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, # 800 -> 400，让一段代码尽量在一整块里
        chunk_overlap=80, # 100 -> 80，调小重叠，防止切断上下文
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""] # 尽量按语义边界切
    )

    chunks = text_splitter.split_documents(documents)

    # 清洗【新增过滤逻辑，过滤掉极短的块】
    # 修改：放宽长度限制，并去掉写死的词
    clean_chunks = []
    for chunk in chunks:
        # 长度大于 10，并且不是纯靠符号堆砌的块
        text = chunk.page_content.strip()
        if len(text) > 10:
            clean_chunks.append(chunk)

    print(f"🧹 清洗后，剩余 {len(clean_chunks)} 个有效块。")
    return clean_chunks

# ===============================
# Celery 异步任务入口（供 API 调用）
# ===============================
@celery_app.task(soft_time_limit=300, time_limit=330)
def async_ingest_document(file_path: str, file_hash: str = ""):
    """Celery 异步任务：读取、切块、向量化入库"""
    try:
        if not os.path.exists(file_path):
            return {"status": "error", "message": "文件不存在"}

        clean_chunks = load_and_chunk(file_path)

        # 【修改】为每个块打上 file_hash 的元数据标签
        for chunk in clean_chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["source"] = os.path.basename(file_path)

        embeddings = get_embeddings()
        Chroma.from_documents(
            documents=clean_chunks,
            embedding=embeddings,
            persist_directory=DB_DIR,
            collection_metadata={"hnsw:space": "cosine"},
        )

        return {"status": "success", "chunk_count": len(clean_chunks)}
    except SoftTimeLimitExceeded:
        return {"status": "error", "message": "入库超时，请拆分文档后重试！"}
    finally:
        if file_hash:
            r.delete(f"upload:{file_hash}")


if __name__ == "__main__":
    TEST_DOC = "data/docs/langchain_overview.md"
    print(f"🧪 [本地测试] 开始同步入库：{TEST_DOC}")
    chunks = load_and_chunk(TEST_DOC)
    embeddings = get_embeddings()
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR, collection_metadata={"hnsw:space": "cosine"})
    print(f"✅️ [本地测试] 入库完成，共 {len(chunks)} 个块。")