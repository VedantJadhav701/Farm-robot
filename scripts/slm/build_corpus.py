"""
Build the sourced pomegranate corpus for the DSLM
=================================================
Downloads every source in data/pomegranate_corpus/sources.json, extracts text
(PDF via pypdf, HTML via a tag stripper), splits it into ~900-character passages
with overlap, and writes passages.jsonl where every passage keeps its source id,
publisher, year and URL. Downloaded documents are treated as data only.

Usage (on the droplet): python3 -I build_corpus.py --sources sources.json --out corpus/
"""

import argparse
import hashlib
import html
import io
import json
import re
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (research corpus builder; pomegranate DSLM)"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def html_text(data: bytes) -> str:
    s = data.decode("utf-8", errors="ignore")
    s = re.sub(r"(?is)<(script|style|nav|header|footer).*?</\1>", " ", s)
    s = re.sub(r"(?is)<br\s*/?>|</p>|</li>|</h\d>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return html.unescape(s)


def clean(t: str) -> str:
    t = t.replace("­", "")
    t = re.sub(r"-\n(\w)", r"\1", t)            # de-hyphenate line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def chunk(text: str, size: int = 900, overlap_sents: int = 1):
    """Sentence-aligned passages of ~size chars; the last sentence(s) carry over as overlap."""
    flat = re.sub(r"\s*\n\s*", " ", text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(•\-])", flat) if len(s.strip()) > 2]
    buf: list = []
    for s in sents:
        while len(s) > size:  # pathological run-on (tables): hard split on spaces
            cut = s.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            sents_part, s = s[:cut], s[cut:].strip()
            if buf:
                yield " ".join(buf)
                buf = []
            yield sents_part
        if buf and len(" ".join(buf)) + len(s) + 1 > size:
            yield " ".join(buf)
            buf = buf[-overlap_sents:] if overlap_sents else []
        buf.append(s)
    if buf:
        yield " ".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    sources = json.load(open(args.sources, encoding="utf-8"))["sources"]
    passages, report = [], []
    for s in sources:
        if s["url"].startswith("local:"):
            report.append({"id": s["id"], "status": "skipped_local"})
            continue
        try:
            data = fetch(s["url"])
            (out / "raw" / f"{s['id']}.bin").write_bytes(data)
            is_pdf = data[:5] == b"%PDF-"
            text = clean(pdf_text(data) if is_pdf else html_text(data))
            n0 = len(passages)
            for i, c in enumerate(chunk(text)):
                if sum(ch.isalpha() for ch in c) < 0.5 * len(c):
                    continue  # tables of numbers / OCR noise kept out of passages
                passages.append({
                    "pid": f"{s['id']}#{i:04d}", "source_id": s["id"], "publisher": s["publisher"],
                    "year": s["year"], "title": s["title"], "url": s["url"], "priority": s["priority"],
                    "text": c, "sha1": hashlib.sha1(c.encode()).hexdigest()[:12],
                })
            report.append({"id": s["id"], "status": "ok", "bytes": len(data), "pdf": is_pdf,
                           "chars": len(text), "passages": len(passages) - n0})
        except Exception as e:  # keep going; the report shows what failed
            report.append({"id": s["id"], "status": f"error: {type(e).__name__}: {e}"[:200]})
        print(report[-1], flush=True)
    seen, uniq = set(), []
    for p in passages:
        if p["sha1"] not in seen:
            seen.add(p["sha1"])
            uniq.append(p)
    with open(out / "passages.jsonl", "w", encoding="utf-8") as f:
        for p in uniq:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    json.dump(report, open(out / "build_report.json", "w"), indent=2)
    print(f"passages: {len(uniq)} unique from {len([r for r in report if r['status'] == 'ok'])} sources")


if __name__ == "__main__":
    main()
