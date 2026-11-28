import re
from pathlib import Path
import pandas as pd
from charset_normalizer import from_bytes


def _natural_key(path):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r'(\d+)', path.name)]


def get_files(paths, recursive=True):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            items = p.rglob("*") if recursive else p.glob("*")
            files += sorted((f for f in items if f.is_file()), key=_natural_key)
        elif p.is_file():
            files.append(p)
    return files


def read_file(path):
    ext = path.suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)

    if ext == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(str(path)).paragraphs)

    if ext == ".pptx":
        from pptx import Presentation
        return "\n".join(shape.text_frame.text
                         for slide in Presentation(str(path)).slides
                         for shape in slide.shapes if shape.has_text_frame)

    if ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None, header=None)
        return "\n".join(" ".join(df.fillna("").astype(str).values.ravel())
                         for df in sheets.values())

    raw = path.read_bytes()
    if b"\x00" in raw[:4096] and raw[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        return None
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")

    best = from_bytes(raw).best()
    text = str(best) if best else raw.decode("utf-8", errors="ignore")

    if ext in (".html", ".htm"):
        text = re.sub(r"<[^>]+>", " ", text)
    return text


def read_documents(files):
    docs, paths, skipped = {}, {}, []
    for f in files:
        try:
            text = read_file(f)
        except Exception as e:
            skipped.append((str(f), str(e)))
            continue
        if text is None:
            skipped.append((str(f), "binary file"))
            continue
        doc_id = f"d{len(docs) + 1}"
        docs[doc_id] = text
        paths[doc_id] = str(f)
    return docs, paths, skipped
