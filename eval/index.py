"""重建评测向量索引。用法：python3 -m eval.index"""
import json
import shutil
from pathlib import Path
from langchain_chroma import Chroma
from app.models import get_embeddings

CORPUS = Path("eval/data/corpus_v2.jsonl")
DB_DIR = "eval/chroma"
COLLECTION = "rgb_eval"
BATCH = 256

def main():
    rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if Path(DB_DIR).exists():
        shutil.rmtree(DB_DIR)

    db = Chroma(
        collection_name=COLLECTION,
        persist_directory=DB_DIR,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"}
    )

    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        db.add_texts(
            texts=[r["text"] for r in batch],
            metadatas=[{"chunk_id": r["chunk_id"]} for r in batch],
            ids=[r["chunk_id"] for r in batch]
        )
        print(f"  {min(i + BATCH, len(rows))}/{len(rows)}")

    print("索引完成，条目数：", db._collection.count())

if __name__ == "__main__":
    main()