"""Read a resume file (PDF or plain text) into text."""
from __future__ import annotations

import io
import re
from pathlib import Path


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    # Some PDFs (e.g. made in Word) turn "ti" / "fi" ligatures into odd characters
    text = text.replace(" ", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"[ \t]+", " ", text).strip()


def read_resume_bytes(data: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        return pdf_to_text(data)
    return data.decode("utf-8", errors="ignore").strip()


def read_resume(path: str | Path) -> str:
    p = Path(path)
    return read_resume_bytes(p.read_bytes(), p.name)
