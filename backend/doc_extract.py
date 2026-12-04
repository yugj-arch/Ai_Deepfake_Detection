"""In-memory text extraction for uploaded PDF and DOCX files. Nothing is written to disk."""

import io
import zipfile
from xml.etree import ElementTree

MAX_DOCX_XML_BYTES = 20 * 1024 * 1024  # zip-bomb guard on the uncompressed body
MAX_PDF_PAGES = 200
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _pdf_text(data: bytes, enough: int) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password protected.")
    parts, total = [], 0
    for number, page in enumerate(reader.pages):
        if number >= MAX_PDF_PAGES or total > enough:
            break
        parts.append(page.extract_text() or "")
        total += len(parts[-1])
    return "\n".join(parts)


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.getinfo("word/document.xml").file_size > MAX_DOCX_XML_BYTES:
            raise ValueError("This document is too large to read.")
        xml = archive.read("word/document.xml")
    # Word writes UTF-8 and no DOCTYPE. Refusing both anything else and any DOCTYPE blocks entity
    # attacks; the NUL check stops UTF-16/32 from hiding the DOCTYPE from this byte search.
    if b"\x00" in xml or b"<!DOCTYPE" in xml:
        raise RuntimeError("Unexpected XML in document body")
    paragraphs = []
    for paragraph in ElementTree.fromstring(xml).iter(_W + "p"):
        pieces = {_W + "tab": "\t", _W + "br": "\n"}
        paragraphs.append("".join(
            (node.text or "") if node.tag == _W + "t" else pieces.get(node.tag, "")
            for node in paragraph.iter()))
    return "\n".join(paragraphs)


def extract_text(file_name: str, data: bytes, limit: int) -> tuple[str, bool]:
    """Returns (text, truncated). Raises ValueError with a message that is safe to show users."""
    suffix = file_name.lower().rsplit(".", 1)[-1]
    if suffix not in ("pdf", "docx"):
        raise ValueError("Only PDF and DOCX files can be converted. Save old .doc files as .docx first.")
    try:
        text = _pdf_text(data, limit) if suffix == "pdf" else _docx_text(data)
    except ImportError:
        raise
    except Exception as e:
        if type(e) is ValueError:  # our own user-facing messages; library subclasses fall through
            raise
        raise ValueError(f"The {suffix.upper()} file could not be read. It may be damaged.") from e
    text = text.strip()
    if not text:
        raise ValueError("This file has no selectable text (it may be a scan). Paste the text instead.")
    return text[:limit], len(text) > limit
