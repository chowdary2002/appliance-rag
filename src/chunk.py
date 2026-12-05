"""
Step 2 - Chunking: blocks -> ~500-token chunks (50-token overlap) with section titles.

Reads   data/processed/blocks.jsonl
Writes  data/processed/chunks.jsonl

Token counts use the bge-small-en-v1.5 tokenizer, so chunks never exceed the
embedding model's 512-token limit.

Run from the repo root:
    python src/chunk.py
"""
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "processed" / "blocks.jsonl"
OUT_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_TOKENS = 450     # body tokens; + section title prefix stays under 512
OVERLAP_TOKENS = 50
MIN_TOKENS = 150     # sections shorter than this are merged with the next one

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def n_tokens(text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def tail_tokens(text: str, n: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[-n:]) if len(ids) > n else text


def split_long(text: str, limit: int):
    """Split one very long block into token windows with overlap."""
    ids = tok.encode(text, add_special_tokens=False)
    step = limit - OVERLAP_TOKENS
    for start in range(0, len(ids), step):
        yield tok.decode(ids[start:start + limit])
        if start + limit >= len(ids):
            break


def make_chunk(meta, section, text, page, page_end, kind, idx):
    prefix = f"{meta['brand']} {meta['model']} ({meta['appliance_type']})"
    if section:
        prefix += f" - {section}"
    return {
        "id": f"{Path(meta['file']).stem}_{idx:05d}",
        "text": f"{prefix}\n{text}",
        "brand": meta["brand"],
        "model": meta["model"],
        "appliance_type": meta["appliance_type"],
        "section_title": section,
        "page": page,
        "page_end": page_end,
        "source_url": meta["source_url"],
        "file": meta["file"],
        "kind": kind,
    }


def chunk_file(blocks):
    """blocks: all blocks of ONE manual, in reading order.

    Text is packed into chunks of up to CHUNK_TOKENS. A new section normally starts a
    new chunk, but very short sections are merged with the next one (the sub-heading
    is kept inline) so chunks are not tiny. Table rows become their own small chunks.
    """
    chunks = []
    meta = blocks[0]
    buf, buf_tokens = [], 0
    buf_page = last_page = None
    has_new = False                  # buf holds text beyond the carried-over overlap
    section = blocks[0]["section"]   # section of the block being read
    chunk_section = section          # section title stored with the current chunk

    def emit():
        chunks.append(make_chunk(meta, chunk_section, " ".join(buf), buf_page,
                                 last_page, "text", len(chunks)))

    def flush(keep_overlap=True):
        nonlocal buf, buf_tokens, buf_page, has_new, chunk_section
        if buf and has_new:
            emit()
        if keep_overlap and buf and has_new:
            overlap = tail_tokens(" ".join(buf), OVERLAP_TOKENS)
            buf, buf_tokens, buf_page = [overlap], n_tokens(overlap), last_page
        else:
            buf, buf_tokens, buf_page = [], 0, None
        has_new = False
        chunk_section = section

    def add(text, t, page):
        nonlocal buf_tokens, buf_page, has_new, last_page
        if buf_page is None:
            buf_page = page
        buf.append(text)
        buf_tokens += t
        has_new = True
        last_page = page

    for b in blocks:
        if b["kind"] == "table_row":
            chunks.append(make_chunk(meta, b["section"], b["text"], b["page"], b["page"],
                                     "table_row", len(chunks)))
            continue

        if b["section"] != section:
            section = b["section"]
            if has_new and buf_tokens >= MIN_TOKENS:
                flush(keep_overlap=False)        # previous section is big enough: close it
            elif not has_new:
                buf, buf_tokens, buf_page = [], 0, None
                chunk_section = section
            # else: previous section was short -> keep filling the same chunk

        if b["is_heading"]:
            if has_new:                          # heading inside a merged chunk: keep it inline
                add(b["text"] + ":", n_tokens(b["text"]) + 1, b["page"])
            continue                             # otherwise it is already in the chunk prefix

        t = n_tokens(b["text"])
        if t > CHUNK_TOKENS:                     # giant block: split it on its own
            flush(keep_overlap=False)
            for piece in split_long(b["text"], CHUNK_TOKENS):
                chunks.append(make_chunk(meta, section, piece, b["page"], b["page"],
                                         "text", len(chunks)))
            last_page = b["page"]
            continue

        if buf_tokens + t > CHUNK_TOKENS:
            flush(keep_overlap=True)
        add(b["text"], t, b["page"])

    flush(keep_overlap=False)
    return chunks


def main():
    by_file = {}
    with open(IN_PATH, encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            by_file.setdefault(b["file"], []).append(b)

    all_chunks = []
    for fname, blocks in by_file.items():
        c = chunk_file(blocks)
        print(f"[ok] {fname}: {len(c)} chunks")
        all_chunks.extend(c)

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for c in all_chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [n_tokens(c["text"]) for c in all_chunks]
    print(f"\nSaved {len(all_chunks)} chunks to {OUT_PATH.relative_to(ROOT)}")
    if sizes:
        print(f"Tokens per chunk: min {min(sizes)}, avg {sum(sizes)//len(sizes)}, max {max(sizes)}")


if __name__ == "__main__":
    main()
