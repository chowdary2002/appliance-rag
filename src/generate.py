"""
Step 5 - Generation: retrieve manual excerpts, then ask a local LLM (Ollama) to
answer ONLY from them, citing pages like [1], [2].

Needs Ollama running with a model pulled, e.g.:
    ollama pull llama3.1:8b
(to use another model:  set RAG_MODEL=llama3.2:3b   before running)

Try it from the repo root:
    python src/generate.py "What does error 4C mean on my Samsung washer?"
    python src/generate.py "How do I reset the router?" --brand Netgear
    python src/generate.py "What does error 4C mean?" --no-rag      (baseline, no manuals)
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ollama                              # noqa: E402
from src.retrieve import retrieve, _load   # noqa: E402

MODEL = os.getenv("RAG_MODEL", "llama3.1:8b")
NOT_FOUND = "I couldn't find this in the available manuals."

SYSTEM_RAG = f"""You are a home appliance troubleshooting assistant.
Answer the user's question using ONLY the numbered manual excerpts provided.

Rules:
- Every fact or step must come from the excerpts. Put the excerpt number in brackets after it, like [1] or [2].
- Give troubleshooting steps as a short numbered list. Keep the answer concise.
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}" and nothing else.
- Do not invent error codes, settings, part names or numbers.
- If a fix involves electrical wiring, gas, refrigerant or opening sealed parts, tell the user to contact a qualified technician."""

SYSTEM_BASELINE = """You are a home appliance troubleshooting assistant.
Answer the user's question concisely. Give troubleshooting steps as a short numbered list."""

# ---- automatic brand / appliance detection from the question ----
APPLIANCE_WORDS = {
    "washer": r"\bwasher\b|\bwashing machine\b|\blaundry\b",
    "refrigerator": r"\bfridge\b|\brefrigerator\b|\bfreezer\b|\bice ?maker\b",
    "microwave": r"\bmicrowave\b",
    "air_conditioner": r"\bair ?conditioner\b|\ba/?c\b|\bair conditioning\b",
    "router": r"\brouter\b|\bwi-?fi\b|\bnighthawk\b",
}


def detect_filters(question: str):
    """Guess brand and appliance type from the question (only if unambiguous)."""
    _, _, chunks, _ = _load()
    brands = sorted({c["brand"] for c in chunks})
    q = question.lower()
    found_b = [b for b in brands if re.search(rf"\b{re.escape(b.lower())}\b", q)]
    found_t = [t for t, pat in APPLIANCE_WORDS.items() if re.search(pat, q)]
    return (found_b[0] if len(found_b) == 1 else None,
            found_t[0] if len(found_t) == 1 else None)


def build_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        body = c["text"].split("\n", 1)[-1]        # drop the "Brand Model - Section" prefix line
        parts.append(f"[{i}] {c['brand']} {c['model']} manual, page {c['page']}, "
                     f"section \"{c['section_title']}\":\n{body}")
    return "\n\n".join(parts)


def _chat(system, user):
    try:
        resp = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            options={"temperature": 0.1, "num_ctx": 4096},
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not reach Ollama model '{MODEL}'. Is Ollama running and the model pulled?\n"
            f"Try:  ollama pull {MODEL}\nOriginal error: {e}") from e
    return resp["message"]["content"].strip()


def answer(question: str, brand: str = None, appliance_type: str = None,
           k: int = 5, use_rag: bool = True, auto_filter: bool = True):
    """
    Returns a dict:
      answer     - the model's answer text
      sources    - list of cited chunks (brand, model, page, section_title, source_url, ...)
      contexts   - texts of all retrieved chunks (for RAGAS evaluation)
      brand, appliance_type - the filters actually used
      latency    - seconds for retrieval + generation
    """
    t0 = time.time()

    if not use_rag:                                      # baseline: LLM alone
        text = _chat(SYSTEM_BASELINE, question)
        return {"answer": text, "sources": [], "contexts": [], "brand": None,
                "appliance_type": None, "latency": round(time.time() - t0, 2)}

    if auto_filter and (brand is None or appliance_type is None):
        b, t = detect_filters(question)
        brand = brand or b
        appliance_type = appliance_type or t

    chunks = retrieve(question, brand=brand, appliance_type=appliance_type, k=k)
    if not chunks and (brand or appliance_type):        # filter too strict -> search everything
        chunks = retrieve(question, k=k)
    if not chunks:
        return {"answer": NOT_FOUND, "sources": [], "contexts": [], "brand": brand,
                "appliance_type": appliance_type, "latency": round(time.time() - t0, 2)}

    user = f"Manual excerpts:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    text = _chat(SYSTEM_RAG, user)

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(chunks)})
    sources = [dict(chunks[n - 1], ref=n) for n in cited]

    return {
        "answer": text,
        "sources": sources,
        "contexts": [c["text"] for c in chunks],
        "retrieved": chunks,
        "brand": brand,
        "appliance_type": appliance_type,
        "latency": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--brand")
    ap.add_argument("--type", dest="appliance_type")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-rag", action="store_true", help="baseline: answer without manuals")
    a = ap.parse_args()

    r = answer(a.question, a.brand, a.appliance_type, a.k, use_rag=not a.no_rag)
    print(f"\nModel: {MODEL} | filters: brand={r['brand']}, type={r['appliance_type']} "
          f"| {r['latency']}s\n")
    print(r["answer"])
    if r["sources"]:
        print("\nSources:")
        for s in r["sources"]:
            print(f"  [{s['ref']}] {s['brand']} {s['model']} manual, p.{s['page']} - {s['section_title']}")
