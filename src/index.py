"""
Step 3 - Indexing: embed chunks with bge-small-en-v1.5 and store them in ChromaDB.

Reads   data/processed/chunks.jsonl
Writes  chroma_db/   (persistent vector database, rebuilt from scratch each run)

Run from the repo root:
    python src/index.py
"""
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "manuals"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH = 64


def main():
    chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
    print(f"Loaded {len(chunks)} chunks")

    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Rebuild from scratch so re-running never creates duplicates
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        texts = [c["text"] for c in batch]
        # bge: passages are embedded WITHOUT the query instruction prefix
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        col.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=emb.tolist(),
            metadatas=[{
                "brand": c["brand"].lower(),          # lower-case for filtering
                "brand_display": c["brand"],
                "model": c["model"],
                "appliance_type": c["appliance_type"],
                "section_title": c["section_title"],
                "page": c["page"],
                "page_end": c["page_end"],
                "source_url": c["source_url"],
                "file": c["file"],
                "kind": c["kind"],
            } for c in batch],
        )
        print(f"  indexed {min(i + BATCH, len(chunks))}/{len(chunks)}")

    print(f"\nDone. {col.count()} chunks stored in {DB_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
