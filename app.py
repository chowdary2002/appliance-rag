"""
Streamlit chat app for the Home Appliance Troubleshooting Assistant.

Run from the repo root (with Ollama running):
    streamlit run app.py
"""

import streamlit as st

from src.generate import MODEL, answer
from src.retrieve import _load

st.set_page_config(page_title="Appliance Troubleshooting Assistant", page_icon="🔧", layout="wide")


@st.cache_resource(show_spinner="Loading manuals and embedding model...")
def load_catalog():
    _, _, chunks, _ = _load()                       # warms up model + DB once
    catalog = {}
    for c in chunks:
        catalog.setdefault(c["appliance_type"], set()).add((c["brand"], c["model"]))
    return catalog


catalog = load_catalog()
TYPE_LABELS = {"washer": "Washer", "refrigerator": "Refrigerator", "microwave": "Microwave",
               "air_conditioner": "Air conditioner", "router": "Wi-Fi router"}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("🔧 Your appliance")
    types = ["Auto-detect"] + sorted(catalog)
    t_choice = st.selectbox("Appliance type", types,
                            format_func=lambda t: TYPE_LABELS.get(t, t))
    if t_choice == "Auto-detect":
        brands = sorted({b for v in catalog.values() for b, _ in v})
    else:
        brands = sorted({b for b, _ in catalog[t_choice]})
    b_choice = st.selectbox("Brand", ["Auto-detect"] + brands)

    k = st.slider("Manual excerpts to use", 3, 8, 5)
    use_rag = st.toggle("Use manuals (RAG)", value=True,
                        help="Turn off to see what the model says without the manuals (baseline).")

    st.divider()
    st.caption("Manuals in the system:")
    for t in sorted(catalog):
        models = ", ".join(f"{b} {m}" for b, m in sorted(catalog[t]))
        st.caption(f"**{TYPE_LABELS.get(t, t)}:** {models}")
    st.caption(f"LLM: `{MODEL}` via Ollama")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- chat ----------------
st.title("Home Appliance Troubleshooting Assistant")
st.caption("Answers come from the official owner's manuals, with page citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['ref']}] {s['brand']} {s['model']}** — page {s['page']}, "
                        f"*{s['section_title'] or 'untitled section'}*")
            body = s["text"].split("\n", 1)[-1]
            st.caption(body[:500] + ("..." if len(body) > 500 else ""))
            if s.get("source_url"):
                st.caption(f"[Open manual]({s['source_url']})")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))
            if m.get("meta"):
                st.caption(m["meta"])

examples = ["What does error code 4C mean on my Samsung washer?",
            "How do I reset my Netgear router to factory settings?",
            "My LG refrigerator is not cooling. What should I check?"]
if not st.session_state.messages:
    st.write("Try one of these:")
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

question = st.chat_input("Describe the problem, e.g. 'My washer shows 4C'")
if not question and st.session_state.get("pending"):
    question = st.session_state.pop("pending")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the manuals..."):
            try:
                r = answer(question,
                           brand=None if b_choice == "Auto-detect" else b_choice,
                           appliance_type=None if t_choice == "Auto-detect" else t_choice,
                           k=k, use_rag=use_rag)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()
        st.markdown(r["answer"])
        show_sources(r["sources"])
        mode = "RAG" if use_rag else "baseline (no manuals)"
        filt = ", ".join(x for x in (r.get("brand"), TYPE_LABELS.get(r.get("appliance_type") or "", ""))
                         if x)
        meta = f"{mode} · {r['latency']}s" + (f" · searched: {filt}" if filt else "")
        st.caption(meta)

    st.session_state.messages.append({"role": "assistant", "content": r["answer"],
                                      "sources": r["sources"], "meta": meta})
