"""
Step 1 - Ingestion: PDF manuals -> cleaned text blocks with page numbers.

Reads   data/manuals.csv  and the PDFs in data/raw/
Writes  data/processed/blocks.jsonl   (one line per text block / table row)

Pages with no real text (scanned pages, or text drawn as shapes like the LG AC
manual) are OCR'd automatically with RapidOCR (pip install rapidocr-onnxruntime).

Run from the repo root:
    python src/ingest.py
    python src/ingest.py --no-ocr     (skip OCR, faster, but scanned pages are lost)
"""
import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import pymupdf  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CSV_PATH = ROOT / "data" / "manuals.csv"
OUT_PATH = ROOT / "data" / "processed" / "blocks.jsonl"

# Pages whose section title matches this are dropped (legal text adds noise).
SKIP_SECTIONS = re.compile(r"warranty|regulatory|fcc|open source|license|declaration of conformity", re.I)

EN_WORDS = {"the", "and", "to", "of", "for", "with", "you", "is", "in", "your", "this", "if", "not", "or"}
ES_WORDS = {"el", "la", "los", "las", "para", "con", "del", "que", "una", "por", "usted", "su", "puede",
            "este", "de", "y", "en", "se", "al", "funciones", "ciclo", "lavado", "agua", "ropa"}
FR_WORDS = {"le", "les", "des", "pour", "avec", "une", "vous", "est", "dans", "du", "votre", "pas", "sur",
            "ce", "et", "eau", "lavage", "fonctions"}


def is_english(text: str) -> bool:
    """Cheap language check: compare counts of common English vs Spanish/French words."""
    words = re.findall(r"[a-záéíóúñèêàçû]+", text.lower())
    if len(words) < 15:          # too short to judge -> keep
        return True
    en = sum(w in EN_WORDS for w in words)
    other = sum(w in ES_WORDS for w in words) + sum(w in FR_WORDS for w in words)
    return en >= other


# Some PDFs (e.g. the Samsung manual) store "fi"/"fl" ligatures in a broken order,
# so "filter" is extracted as "fliter", "sufficient" as "suffci ient", "floor" as "fol or".
LIGATURE_FIXES = [
    (re.compile(r"fci i"), "fici"),     # suffci ient -> sufficient, effci iency -> efficiency
    (re.compile(r"fni "), "fin"),       # fni al -> final, fni ished -> finished
    (re.compile(r"fol "), "flo"),       # fol or -> floor, overfol w -> overflow
    (re.compile(r"fliter"), "filter"),  # fliter -> filter
]


def fix_ligatures(text: str) -> str:
    for pat, rep in LIGATURE_FIXES:
        text = pat.sub(rep, text)
    return text


def normalize_line(line: str) -> str:
    """Used to spot repeated headers/footers: drop digits and extra spaces."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", line)).strip().lower()


OCR_DPI = 200
_ocr_engine = None


def ocr_blocks(page):
    """OCR one page with RapidOCR and group the text lines into paragraph blocks."""
    global _ocr_engine
    import numpy as np
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()

    pix = page.get_pixmap(dpi=OCR_DPI)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    result, _ = _ocr_engine(img)
    if not result:
        return []

    scale = 72 / OCR_DPI                     # pixels -> PDF points
    lines = []
    for box, text, conf in result:
        if float(conf) < 0.5 or not text.strip():
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        h = (max(ys) - min(ys)) * scale
        lines.append({"x0": min(xs) * scale, "y0": min(ys) * scale,
                      "y1": max(ys) * scale, "h": h, "text": text.strip()})

    # reading order: by column (page split in thirds), then top to bottom
    col_w = page.rect.width / 3
    lines.sort(key=lambda l: (int(l["x0"] // col_w), l["y0"]))

    # merge lines into paragraphs: same column, left edges aligned, small vertical gap
    blocks, cur = [], None
    for l in lines:
        if (cur and abs(l["x0"] - cur["x0"]) < 25 and l["y0"] - cur["y1"] < 1.2 * l["h"]
                and abs(l["h"] - cur["h"]) < 0.35 * cur["h"]):
            cur["lines"].append(l["text"])
            cur["y1"] = l["y1"]
        else:
            cur = {"x0": l["x0"], "y1": l["y1"], "h": l["h"], "lines": [l["text"]]}
            blocks.append(cur)
    # OCR box height is ~1.3x the font size
    return [{"lines": b["lines"], "size": b["h"] / 1.3, "bold": False} for b in blocks]


# Generic labels that look like headings but are not section titles
GENERIC_LABELS = {"warning", "caution", "note", "notes", "important", "danger", "notice",
                  "tip", "tips", "example", "english", "savetheseinstructions"}
# Print artifacts / download stamps found in some PDFs
JUNK_LINE = re.compile(r"^untitled-\d+|manual downloaded from|^\d{4}-\d{2}-\d{2}\s+\d{1,2}:\d{2}", re.I)
DOT_LEADER = re.compile(r"(\.\s?){4,}\s*\d+\s*$")
CONTENTS_TITLE = re.compile(r"^(table of )?contents$", re.I)
MARGIN = 0.08          # top/bottom 8% of the page = header/footer zone


def extract_pdf(pdf_path: Path, use_ocr: bool):
    doc = pymupdf.open(pdf_path)

    # ---- pass 1: collect blocks + font sizes for every page ----
    pages = []
    all_sizes = []
    n_ocr = 0
    for pno, page in enumerate(doc, start=1):
        H = page.rect.height or 1
        d = page.get_text("dict")
        blocks = []
        for b in d["blocks"]:
            if b.get("type") != 0:      # 0 = text block, skip images
                continue
            lines, sizes, bold = [], [], False
            for ln in b["lines"]:
                if abs(ln["dir"][1]) > 0.1:      # rotated text = side tabs, skip
                    continue
                txt = "".join(s["text"] for s in ln["spans"]).strip()
                if not txt or JUNK_LINE.search(txt):
                    continue
                lines.append(txt)
                for s in ln["spans"]:
                    if s["text"].strip():
                        sizes.extend([s["size"]] * len(s["text"]))
                        bold = bold or bool(s["flags"] & 16)
            if lines:
                y = b["bbox"][1] / H
                blocks.append({"lines": lines, "size": max(sizes) if sizes else 0, "bold": bold,
                               "margin": y < MARGIN or y > 1 - MARGIN})
                all_sizes.extend(sizes)

        # Scanned page / text drawn as shapes: no real text -> OCR it
        if sum(len(" ".join(b["lines"])) for b in blocks) < 40 and use_ocr:
            try:
                blocks = ocr_blocks(page)
                n_ocr += 1
                for b in blocks:
                    all_sizes.extend([b["size"]] * len(" ".join(b["lines"])))
            except Exception as e:
                print(f"    OCR failed on page {pno}: {e}")
        pages.append(blocks)

    body_size = statistics.median(all_sizes) if all_sizes else 10

    # ---- pass 2: find repeated header/footer lines ----
    # anywhere on the page: repeated on 30%+ of pages (small-font lines only)
    # in the top/bottom margin: repeated on 3+ pages (running headers, chapter footers)
    n_pages = len(pages)
    any_count, margin_count = Counter(), Counter()
    for blocks in pages:
        any_count.update({normalize_line(l) for b in blocks if b["size"] < body_size * 1.15
                          for l in b["lines"]})
        margin_count.update({normalize_line(l) for b in blocks if b.get("margin")
                             for l in b["lines"]})
    repeated = {l for l, c in any_count.items() if n_pages >= 5 and c >= 0.3 * n_pages and len(l) < 80}
    repeated_margin = {l for l, c in margin_count.items() if c >= 3}

    # ---- pass 3: clean, detect headings, track section ----
    results = []
    section = ""
    for pno, blocks in enumerate(pages, start=1):
        all_lines = [l for b in blocks for l in b["lines"]]
        page_text = " ".join(all_lines)
        if not is_english(page_text):
            continue
        # table-of-contents pages add noise -> skip
        if (sum(bool(DOT_LEADER.search(l)) for l in all_lines) >= 3
                or any(CONTENTS_TITLE.match(l.strip()) for l in all_lines[:6])):
            continue
        for b in blocks:
            big = b["size"] >= body_size * 1.15
            lines = []
            for l in b["lines"]:
                n = normalize_line(l)
                if b.get("margin") and n in repeated_margin:
                    continue
                if not big and n in repeated:
                    continue
                if re.fullmatch(r"[\d\s\-–]+", l):        # bare page numbers
                    continue
                lines.append(l)
            if not lines:
                continue
            text = fix_ligatures(re.sub(r"\s+", " ", " ".join(lines)).strip())
            if len(text) < 3:
                continue
            is_heading = (
                len(text) < 80
                and not text.endswith(".")
                and (big or (b["bold"] and len(text) < 50))
                and re.sub(r"[^a-z]", "", text.lower()) not in GENERIC_LABELS
                and re.search(r"[A-Za-z]{3}", text) is not None
                and not re.match(r"(figure|table)\s+\d", text, re.I)   # captions
            )
            if is_heading:
                section = text
            if SKIP_SECTIONS.search(section):
                continue
            results.append({"page": pno, "section": section, "text": text,
                            "is_heading": is_heading, "kind": "text"})

        # ---- tables (error-code tables etc.) -> one record per row ----
        try:
            tables = doc[pno - 1].find_tables()
            for t in tables.tables:
                rows = t.extract()
                if len(rows) < 2 or len(rows[0]) < 2:
                    continue
                header = [fix_ligatures((c or "").replace("\n", " ").strip()) for c in rows[0]]
                for row in rows[1:]:
                    cells = [fix_ligatures((c or "").replace("\n", " ").strip()) for c in row]
                    cells = [c if re.search(r"\w", c) else "" for c in cells]
                    if sum(bool(c) for c in cells) < 2:     # need at least 2 filled cells
                        continue
                    parts = [f"{h}: {c}" if h else c for h, c in zip(header, cells) if c]
                    results.append({"page": pno, "section": section, "text": "; ".join(parts),
                                    "is_heading": False, "kind": "table_row"})
        except Exception:
            pass  # find_tables can fail on odd layouts; text blocks still cover the content

    return results, n_pages, n_ocr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ocr", action="store_true", help="do not OCR pages that have no text")
    args = ap.parse_args()

    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        manuals = list(csv.DictReader(f))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for m in manuals:
            pdf = RAW_DIR / m["file"].strip()
            if not pdf.exists():
                print(f"[skip] {pdf.name} not found in data/raw/")
                continue
            blocks, n_pages, n_ocr = extract_pdf(pdf, not args.no_ocr)
            for b in blocks:
                b.update({
                    "file": pdf.name,
                    "brand": m["brand"].strip(),
                    "model": m["model"].strip(),
                    "appliance_type": m["appliance_type"].strip().lower(),
                    "source_url": m.get("source_url", "").strip(),
                })
                out.write(json.dumps(b, ensure_ascii=False) + "\n")
            n_rows = sum(b["kind"] == "table_row" for b in blocks)
            ocr_note = f", {n_ocr} pages OCR'd" if n_ocr else ""
            print(f"[ok]   {pdf.name}: {n_pages} pages -> {len(blocks)} blocks "
                  f"({n_rows} table rows{ocr_note})")
            total += len(blocks)

    print(f"\nSaved {total} blocks to {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
