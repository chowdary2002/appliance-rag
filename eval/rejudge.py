import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "eval" / "results" / "raw_results.jsonl"
BACKUP = ROOT / "eval" / "results" / "raw_results_before_rejudge.jsonl"
TEST_SET = ROOT / "eval" / "test_set.json"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", os.getenv("RAG_MODEL", "llama3.1:8b"))

PROMPT = """You are grading an answer from a home appliance support assistant.

Question: {question}

Reference answer (the key facts from the official manual):
{reference}

Assistant's answer:
{answer}

Step 1. List the key facts in the reference answer.
Step 2. For each key fact, decide whether the assistant's answer states it (same meaning is
enough; wording, order and formatting do not matter).
Step 3. Give a score:
  2 = CORRECT: the answer states the main key facts and does not contradict the reference.
      Extra helpful details, safety tips, or advice to contact service do NOT lower the score.
  1 = PARTIAL: the answer states some key facts but misses an important one, or includes
      something that conflicts with the reference.
  0 = WRONG: the answer misses the main point, gives different facts/numbers/codes,
      or says it cannot answer.

Examples:
- Reference "Clean the pump filter 5 or 6 times a year." / Answer "Clean it 5-6 times per year
  to prevent clogging, unplug first." -> 2
- Reference "Default password is 'password', user name 'admin'." / Answer "User name admin;
  the password is printed on the label." -> 1
- Reference "Warm is 95°F or below." / Answer "Warm is about 105°F." -> 0

Reply in JSON only:
{{"key_facts_found": "short list", "score": 0 or 1 or 2, "reason": "one short sentence"}}"""


def judge(question, reference, answer):
    for _ in range(3):
        try:
            r = ollama.chat(model=JUDGE_MODEL, format="json",
                            messages=[{"role": "user", "content": PROMPT.format(
                                question=question, reference=reference, answer=answer)}],
                            options={"temperature": 0})
            d = json.loads(r["message"]["content"])
            return max(0, min(2, int(d.get("score", 0)))), str(d.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return 0, "judge parse error"


def main():
    if not RAW.exists():
        sys.exit("No eval/results/raw_results.jsonl found. Run eval/run_eval.py first.")
    if not BACKUP.exists():
        shutil.copy(RAW, BACKUP)
    rows = [json.loads(l) for l in open(BACKUP, encoding="utf-8") if l.strip()]
    refs = {t["id"]: t["reference_answer"] for t in json.load(open(TEST_SET, encoding="utf-8"))}

    print(f"Re-grading {len(rows)} questions with judge: {JUDGE_MODEL}\n")
    t0 = time.time()
    for n, r in enumerate(rows, 1):
        r["judge_model"] = JUDGE_MODEL
        if r["answerable"]:
            ref = refs.get(r["id"], "")
            if r.get("rag_refused"):
                r["rag_correctness"], r["rag_correctness_reason"] = 0, "refused"
            else:
                r["rag_correctness"], r["rag_correctness_reason"] = judge(r["question"], ref, r["rag_answer"])
            r["base_correctness"], r["base_correctness_reason"] = judge(r["question"], ref, r["base_answer"])
        print(f"[{n}/{len(rows)}] {r['id']}  RAG={r['rag_correctness']}  BASE={r['base_correctness']}"
              f"  ({time.time() - t0:.0f}s)")

    with open(RAW, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ans = [r for r in rows if r["answerable"]]
    print("\nScore counts (answerable questions):")
    print("  RAG     :", dict(sorted(Counter(r["rag_correctness"] for r in ans).items())))
    print("  Baseline:", dict(sorted(Counter(r["base_correctness"] for r in ans).items())))
    print("\nDone. Now run:  python eval/summarize.py")


if __name__ == "__main__":
    main()