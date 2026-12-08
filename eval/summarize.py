"""
Turn eval/results/raw_results.jsonl into report-ready tables and charts.

Writes (in eval/results/):
    results.csv                one row per question, all answers and scores
    summary.md                 metric tables to paste into the report
    chart_overall.png          baseline vs RAG on the main metrics
    chart_by_category.png      fully-correct rate per question category
    chart_retrieval.png        retrieval hit@5 per manual

Run from the repo root:
    python eval/summarize.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "results"
RAW = OUT / "raw_results.jsonl"

# colors: categorical slot 1 (blue) = RAG, slot 2 (orange) = baseline; text in neutral inks
RAG_C, BASE_C = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CATEGORY_NAMES = {"error_code": "Error codes", "how_to": "How-to", "maintenance": "Maintenance",
                  "spec": "Specs", "troubleshooting": "Trouble-\nshooting", "unanswerable": "Unanswerable"}
MANUAL_NAMES = {"washer": "Samsung washer", "refrigerator": "LG refrigerator",
                "microwave": "GE microwave", "air_conditioner": "LG air conditioner",
                "router": "Netgear router"}


def pct(x):
    return round(100 * x, 1)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, labels, base_vals, rag_vals, ylabel):
    import numpy as np
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, base_vals, w, color=BASE_C, label="Baseline (LLM only)")
    b2 = ax.bar(x + w / 2 + 0.01, rag_vals, w, color=RAG_C, label="RAG (with manuals)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT, fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel(ylabel, color=TEXT2)
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9,
              labelcolor=TEXT)


def main():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")

    ans = df[df.answerable]
    una = df[~df.answerable]
    n, na, nu = len(df), len(ans), len(una)

    m = {
        "Fully correct (score 2)": (pct((ans.base_correctness == 2).mean()),
                                    pct((ans.rag_correctness == 2).mean())),
        "At least partially correct (score >= 1)": (pct((ans.base_correctness >= 1).mean()),
                                                     pct((ans.rag_correctness >= 1).mean())),
        "Wrong answers (score 0)": (pct((ans.base_correctness == 0).mean()),
                                    pct((ans.rag_correctness == 0).mean())),
        "Mean correctness (0-2)": (round(ans.base_correctness.mean(), 2),
                                   round(ans.rag_correctness.mean(), 2)),
        "Unanswerable questions correctly declined": (pct(una.base_refused.mean()) if nu else None,
                                                      pct(una.rag_refused.mean()) if nu else None),
        "Avg latency (s)": (round(df.base_latency.mean(), 1), round(df.rag_latency.mean(), 1)),
    }
    rag_only = {
        "Retrieval hit@5": pct(ans.hit_at_5.mean()),
        "Mean reciprocal rank (MRR)": round(ans.reciprocal_rank.mean(), 3),
        "Answers citing a correct page": pct(ans.citation_correct.mean()),
        "Faithfulness (judge, 0-1)": round(ans.rag_faithfulness.mean(), 3),
        "Fully supported answers": pct((ans.rag_faithfulness == 1.0).mean()),
        "Answers with unsupported claims": pct((ans.rag_faithfulness < 1.0).mean()),
        "Answerable questions wrongly declined": pct(ans.rag_refused.mean()),
    }

    # ---------------- summary.md ----------------
    lines = [f"# Evaluation results\n",
             f"Questions: {n} ({na} answerable, {nu} unanswerable) · generator: "
             f"`{df.model.iloc[0]}` · judge: `{df.judge_model.iloc[0]}`\n",
             "## Baseline vs RAG (answerable questions unless noted)\n",
             "| Metric | Baseline (LLM only) | RAG |", "|---|---|---|"]
    for k, (b, r) in m.items():
        suf = "%" if k not in ("Mean correctness (0-2)", "Avg latency (s)") else ""
        lines.append(f"| {k} | {b}{suf} | {r}{suf} |")
    lines += ["\n## RAG-only metrics\n", "| Metric | Value |", "|---|---|"]
    for k, v in rag_only.items():
        suf = "" if k in ("Mean reciprocal rank (MRR)", "Faithfulness (judge, 0-1)") else "%"
        lines.append(f"| {k} | {v}{suf} |")

    lines += ["\n## By category (fully correct %)\n",
              "| Category | n | Baseline | RAG |", "|---|---|---|---|"]
    cat = df.groupby("category").agg(n=("id", "count"),
                                     base=("base_correctness", lambda s: pct((s == 2).mean())),
                                     rag=("rag_correctness", lambda s: pct((s == 2).mean())))
    for c, r in cat.iterrows():
        lines.append(f"| {c} | {r.n} | {r.base}% | {r.rag}% |")

    lines += ["\n## By manual\n", "| Manual | n | Hit@5 | Baseline fully correct | RAG fully correct |",
              "|---|---|---|---|---|"]
    man = ans.groupby("appliance_type").agg(n=("id", "count"), hit=("hit_at_5", "mean"),
                                            base=("base_correctness", lambda s: (s == 2).mean()),
                                            rag=("rag_correctness", lambda s: (s == 2).mean()))
    for t, r in man.iterrows():
        lines.append(f"| {MANUAL_NAMES.get(t, t)} | {r.n} | {pct(r.hit)}% | {pct(r.base)}% | {pct(r.rag)}% |")

    lines += ["\n## Questions where RAG was not fully correct\n",
              "| ID | Question | RAG score | Hit@5 | Judge reason |", "|---|---|---|---|---|"]
    for _, r in df[df.rag_correctness < 2].iterrows():
        hit = "" if pd.isna(r.get("hit_at_5")) else ("yes" if r.hit_at_5 else "no")
        reason = str(r.get("rag_correctness_reason", "")).replace("|", "/")[:120]
        lines.append(f"| {r.id} | {r.question} | {r.rag_correctness} | {hit} | {reason} |")

    lines += ["\n_Definitions_: correctness is judged by an LLM against the reference answer from the "
              "manual (2 correct, 1 partial, 0 wrong). Faithfulness is judged by an LLM against the "
              "retrieved excerpts (1 all claims supported, 0.5 partly, 0 not supported). Hit@5 = a top-5 "
              "retrieved chunk comes from a correct manual page. Page numbers are PDF page numbers."]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------------- charts ----------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=200)
    labels = ["Fully\ncorrect", "At least\npartially correct", "Wrong\nanswers", "Unanswerable\ncorrectly declined"]
    keys = ["Fully correct (score 2)", "At least partially correct (score >= 1)",
            "Wrong answers (score 0)", "Unanswerable questions correctly declined"]
    grouped_bars(ax, labels, [m[k][0] or 0 for k in keys], [m[k][1] or 0 for k in keys], "% of questions")
    ax.set_title("Baseline vs RAG", loc="left", color=TEXT, fontsize=13, fontweight="bold", pad=30)
    fig.tight_layout()
    fig.savefig(OUT / "chart_overall.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=200)
    cats = [c for c in cat.index]
    grouped_bars(ax, [CATEGORY_NAMES.get(c, c) for c in cats], cat.base.tolist(), cat.rag.tolist(),
                 "% fully correct")
    ax.set_title("Fully correct answers by question type", loc="left", color=TEXT,
                 fontsize=13, fontweight="bold", pad=30)
    fig.tight_layout()
    fig.savefig(OUT / "chart_by_category.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
    names = [MANUAL_NAMES.get(t, t) for t in man.index]
    vals = [pct(v) for v in man.hit]
    bars = ax.bar(names, vals, 0.5, color=RAG_C)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%",
                ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Hit@5 (%)", color=TEXT2)
    ax.tick_params(axis="x", labelcolor=TEXT)
    style(ax)
    ax.set_title("Retrieval hit@5 by manual", loc="left", color=TEXT, fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(OUT / "chart_retrieval.png")
    plt.close(fig)

    print((OUT / "summary.md").read_text(encoding="utf-8").split("## By category")[0])
    print(f"Saved results.csv, summary.md and 3 charts to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
