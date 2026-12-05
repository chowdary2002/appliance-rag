"""
Step 4 - Hybrid retrieval: vector search (ChromaDB) + BM25 keyword search,
merged with Reciprocal Rank Fusion (RRF), filtered by brand / appliance type.

Use from code (generate.py and app.py will import it like this):
    from src.retrieve import retrieve
    chunks = retrieve("Samsung washer error 4C", brand="Samsung", appliance_type="washer", k=5)

Try it from the command line (repo root):
    python src/retrieve.py "What does error 4C mean?" --brand Samsung --type washer
    python src/retrieve.py "How do I reset the router?"
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "manuals"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CANDIDATES = 20   # how many results each method contributes before fusion
RRF_K = 60        # standard RRF constant
STOP = {"the", "a", "an", "is", "my", "i", "do", "how", "what", "to", "of", "and",
        "on", "in", "it", "does", "should", "can", "why", "for", "me", "with"}


# Error codes: short tokens mixing letters+digits (4C, E15, 5C) or 2-3 capital letters (DE, UE, OE)
CODE_TOKEN = re.compile(r"\b(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{2,5}\b", re.I)
CAPS_CODE = re.compile(r"\b[A-Z][A-Za-z][A-Z]?\b")
NOT_CODES = {"ac", "lg", "ge", "tv", "us", "ok", "it", "is", "on", "my", "wifi", "usb", "lan", "wan"}


def find_codes(query: str):
    codes = {m.group().lower() for m in CODE_TOKEN.finditer(query)}
    codes |= {m.group().lower() for m in CAPS_CODE.finditer(query)}
    return codes - NOT_CODES


def bm25_tokens(text: str):
    # keeps codes like "4c", "de", "e15" as separate tokens
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


@lru_cache(maxsize=1)
def _load():
    """Load model, DB and BM25 index once (cached for Streamlit / repeated calls)."""
    model = SentenceTransformer(MODEL_NAME)
    col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
    bm25 = BM25Okapi([bm25_tokens(c["text"]) for c in chunks])
    return model, col, chunks, bm25


def _where(brand, appliance_type):
    conds = []
    if brand:
        conds.append({"brand": brand.lower()})
    if appliance_type:
        conds.append({"appliance_type": appliance_type.lower()})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def retrieve(query: str, brand: str = None, appliance_type: str = None, k: int = 5):
    """Return the top-k chunks (dicts) for a query, best first."""
    model, col, chunks, bm25 = _load()

    # ---- vector search ----
    q_emb = model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[q_emb], n_results=CANDIDATES,
                    where=_where(brand, appliance_type))
    vector_ids = res["ids"][0]

    # ---- BM25 keyword search (same filters) ----
    scores = bm25.get_scores(bm25_tokens(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    bm25_ids = []
    for i in order:
        c = chunks[i]
        if scores[i] <= 0:
            break
        if brand and c["brand"].lower() != brand.lower():
            continue
        if appliance_type and c["appliance_type"] != appliance_type.lower():
            continue
        bm25_ids.append(c["id"])
        if len(bm25_ids) == CANDIDATES:
            break

    # ---- exact error-code matches (e.g. "4C") form a third ranked list ----
    codes = find_codes(query)
    code_ids = []
    if codes:
        for i in order:
            c = chunks[i]
            if brand and c["brand"].lower() != brand.lower():
                continue
            if appliance_type and c["appliance_type"] != appliance_type.lower():
                continue
            if codes & set(re.findall(r"[a-z0-9]+", c["text"].lower())):
                code_ids.append(c["id"])
                if len(code_ids) == CANDIDATES:
                    break

    # ---- Reciprocal Rank Fusion ----
    fused = {}
    for ranked, weight in ((vector_ids, 1.0), (bm25_ids, 1.0), (code_ids, 2.0)):
        for rank, cid in enumerate(ranked):
            fused[cid] = fused.get(cid, 0) + weight / (RRF_K + rank + 1)
    top_ids = sorted(fused, key=fused.get, reverse=True)[:k]

    by_id = {c["id"]: c for c in chunks}
    out = []
    for cid in top_ids:
        c = dict(by_id[cid])
        c["score"] = round(fused[cid], 4)
        c["in_vector"] = cid in vector_ids
        c["in_bm25"] = cid in bm25_ids
        out.append(c)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--brand")
    ap.add_argument("--type", dest="appliance_type")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()

    for n, c in enumerate(retrieve(a.query, a.brand, a.appliance_type, a.k), 1):
        src = "+".join(m for m, f in (("vector", c["in_vector"]), ("bm25", c["in_bm25"])) if f)
        print(f"\n#{n}  {c['brand']} {c['model']}  p.{c['page']}  [{c['section_title']}]  "
              f"score={c['score']}  ({src})")
        print("   " + c["text"][:300].replace("\n", " | ") + ("..." if len(c["text"]) > 300 else ""))
