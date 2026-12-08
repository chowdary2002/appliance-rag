"""
Evaluation: run every test question in BASELINE (LLM only) and RAG mode, then score them.

Metrics per question
  - retrieval hit@5 and reciprocal rank (RAG): did a retrieved chunk come from the right manual page?
  - citation correct (RAG): does at least one cited source point to a correct page?
  - correctness (both): LLM judge compares the answer with the reference answer -> 0 wrong, 1 partial, 2 correct
  - faithfulness (RAG): LLM judge checks the answer is supported by the retrieved excerpts -> 0 / 0.5 / 1
  - unanswerable questions: correct only if the system says it could not find the answer
  - latency (seconds)

Results are appended to eval/results/raw_results.jsonl after every question, so you can stop
(Ctrl+C) and run again: finished questions are skipped.

Run from the repo root (Ollama must be running):
    python eval/run_eval.py                 all 50 questions (~45-60 min)
    python eval/run_eval.py --limit 3       quick test on the first 3 questions
    python eval/run_eval.py --fresh         delete old results and start over

Optional: use a different model as the judge (reduces self-grading bias):
    set JUDGE_MODEL=qwen2.5:7b
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ollama                                    # noqa: E402
from src.generate import MODEL, NOT_FOUND, answer  # noqa: E402

TEST_SET = ROOT / "eval" / "test_set.json"
OUT_DIR = ROOT / "eval" / "results"
RAW = OUT_DIR / "raw_results.jsonl"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)

REFUSAL = re.compile(
    r"couldn.t find|could not find|can.t find|cannot find|not (?:mentioned|covered|included|"
    r"available|provided|found)|no information|does not (?:contain|mention|include|provide)|"
    r"do(?:es)? not have (?:any )?information|isn.t (?:mentioned|covered)|unable to find",
    re.I)


# ---------------------------------------------------------------- judge
def judge_json(prompt: str) -> dict:
    for attempt in range(3):
        try:
            r = ollama.chat(model=JUDGE_MODEL, format="json",
                            messages=[{"role": "user", "content": prompt}],
                            options={"temperature": 0})
            return json.loads(r["message"]["content"])
        except (json.JSONDecodeError, KeyError):
            continue
    return {}


def judge_correctness(question, reference, ans):
    prompt = f"""You are grading an answer from a home appliance support assistant.

Question: {question}
Reference answer (from the official manual): {reference}
Assistant's answer: {ans}

Score the assistant's answer against the reference:
2 = correct: contains the key facts/steps of the reference and nothing that contradicts it
1 = partially correct: some key facts are right, but important parts are missing or slightly wrong
0 = wrong: misses the main point, contradicts the reference, or invents different facts

Reply in JSON: {{"score": 0, 1 or 2, "reason": "one short sentence"}}"""
    r = judge_json(prompt)
    try:
        return max(0, min(2, int(r.get("score", 0)))), r.get("reason", "")
    except (TypeError, ValueError):
        return 0, "judge parse error"


def judge_faithfulness(ans, contexts):
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    prompt = f"""You are checking whether an answer is supported by source excerpts.

Excerpts:
{ctx}

Answer:
{ans}

Is every factual claim and step in the answer supported by the excerpts?
"yes" = all claims supported; "partial" = most supported but at least one claim is not;
"no" = the main claims are not supported by the excerpts.

Reply in JSON: {{"verdict": "yes", "partial" or "no", "reason": "one short sentence"}}"""
    r = judge_json(prompt)
    v = str(r.get("verdict", "no")).lower().strip()
    return {"yes": 1.0, "partial": 0.5}.get(v, 0.0), v, r.get("reason", "")


def is_refusal(ans: str) -> bool:
    return NOT_FOUND.lower()[:25] in ans.lower() or bool(REFUSAL.search(ans))


# ---------------------------------------------------------------- retrieval metrics
def page_match(chunk, item):
    if chunk.get("file") != item["file"]:
        return False
    lo, hi = chunk["page"], chunk.get("page_end") or chunk["page"]
    return any(lo <= p <= hi for p in item["gold_pages"])


def retrieval_metrics(retrieved, item):
    rr, hit = 0.0, False
    for rank, c in enumerate(retrieved, 1):
        if page_match(c, item):
            hit, rr = True, 1.0 / rank
            break
    return hit, rr


# ---------------------------------------------------------------- main loop
def evaluate(item):
    q = item["question"]
    row = {"id": item["id"], "question": q, "category": item["category"],
           "brand": item["brand"], "appliance_type": item["appliance_type"],
           "answerable": item["answerable"], "model": MODEL, "judge_model": JUDGE_MODEL}

    # ---------- RAG ----------
    r = answer(q)
    row.update({
        "rag_answer": r["answer"],
        "rag_latency": r["latency"],
        "rag_filters": f"{r.get('brand')}/{r.get('appliance_type')}",
        "rag_retrieved": [f"{c['file']}:p{c['page']}" for c in r.get("retrieved", [])],
        "rag_cited": [f"{s['file']}:p{s['page']}" for s in r["sources"]],
    })
    if item["answerable"]:
        hit, rr = retrieval_metrics(r.get("retrieved", []), item)
        row["hit_at_5"], row["reciprocal_rank"] = hit, rr
        row["citation_correct"] = any(page_match(s, item) for s in r["sources"])
        row["rag_refused"] = is_refusal(r["answer"])
        row["rag_correctness"], row["rag_correctness_reason"] = (
            (0, "refused") if row["rag_refused"] else
            judge_correctness(q, item["reference_answer"], r["answer"]))
        if row["rag_refused"]:
            row["rag_faithfulness"], row["rag_faith_verdict"], row["rag_faith_reason"] = 1.0, "refused", ""
        else:
            row["rag_faithfulness"], row["rag_faith_verdict"], row["rag_faith_reason"] = \
                judge_faithfulness(r["answer"], r["contexts"])
    else:
        row["rag_refused"] = is_refusal(r["answer"])
        row["rag_correctness"] = 2 if row["rag_refused"] else 0
        row["rag_correctness_reason"] = "correctly refused" if row["rag_refused"] else "answered an unanswerable question"
        row["rag_faithfulness"] = 1.0 if row["rag_refused"] else None

    # ---------- BASELINE ----------
    b = answer(q, use_rag=False)
    row["base_answer"], row["base_latency"] = b["answer"], b["latency"]
    row["base_refused"] = is_refusal(b["answer"])
    if item["answerable"]:
        row["base_correctness"], row["base_correctness_reason"] = \
            judge_correctness(q, item["reference_answer"], b["answer"])
    else:
        row["base_correctness"] = 2 if row["base_refused"] else 0
        row["base_correctness_reason"] = "correctly refused" if row["base_refused"] else "answered an unanswerable question"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--fresh", action="store_true", help="delete previous results first")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.fresh and RAW.exists():
        RAW.unlink()
    done = set()
    if RAW.exists():
        done = {json.loads(l)["id"] for l in open(RAW, encoding="utf-8") if l.strip()}

    items = json.load(open(TEST_SET, encoding="utf-8"))
    if a.limit:
        items = items[:a.limit]
    todo = [it for it in items if it["id"] not in done]
    print(f"Model: {MODEL} | judge: {JUDGE_MODEL} | {len(todo)} questions to run "
          f"({len(done)} already done)\n")

    t0 = time.time()
    for n, item in enumerate(todo, 1):
        row = evaluate(item)
        with open(RAW, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        hit = row.get("hit_at_5")
        print(f"[{n}/{len(todo)}] {item['id']} {item['category']:<15} "
              f"RAG={row['rag_correctness']} BASE={row['base_correctness']} "
              f"hit={'-' if hit is None else int(hit)}  ({time.time() - t0:.0f}s)")

    print(f"\nSaved to {RAW.relative_to(ROOT)}. Now run:  python eval/summarize.py")


if __name__ == "__main__":
    main()
