"""
Tests for PDF / DOCX text extraction (POST /extract/text).
Run: python -m pytest tests/test_doc_upload.py -q
"""

import io
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient

import backend.main as bm


@pytest.fixture(scope="module")
def client():
    # No context manager: extraction needs no models, so skip startup loading.
    return TestClient(bm.app)


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    bm._rate_hits.clear()
    yield
    bm._rate_hits.clear()


def _pdf(text: str = "") -> bytes:
    """Minimal one-page PDF; an empty string gives a page with no text layer."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    return bytes(out)


def _docx(*paragraphs: str, prolog: str = "") -> bytes:
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = f'<?xml version="1.0"?>{prolog}<w:document xmlns:w="{ns}"><w:body>{body}</w:body></w:document>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def _post(client, name: str, data: bytes):
    return client.post("/extract/text", files={"file": (name, data, "application/octet-stream")})


def test_pdf_text_is_extracted(client):
    r = _post(client, "report.pdf", _pdf("Hello forensic world"))
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "Hello forensic world", "truncated": False}


def test_docx_paragraphs_are_extracted(client):
    r = _post(client, "Essay.DOCX", _docx("First paragraph.", "Second paragraph."))
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "First paragraph.\nSecond paragraph."


def test_long_document_is_truncated_to_text_limit(client):
    r = _post(client, "long.docx", _docx("a" * (bm.MAX_TEXT_CHARS + 500)))
    assert r.status_code == 200, r.text
    assert r.json()["truncated"] is True
    assert len(r.json()["text"]) == bm.MAX_TEXT_CHARS


@pytest.mark.parametrize("name,data,expected", [
    ("scan.pdf", _pdf(""), "no selectable text"),
    ("broken.pdf", b"not a pdf at all", "could not be read"),
    ("broken.docx", b"not a zip at all", "could not be read"),
    ("bomb.docx", _docx("x", prolog='<!DOCTYPE d [<!ENTITY a "aaaa">]>'), "could not be read"),
    ("old.doc", b"\xd0\xcf\x11\xe0", "Only PDF and DOCX"),
    ("empty.pdf", b"", "Empty upload"),
])
def test_unreadable_documents_get_a_clear_400(client, name, data, expected):
    r = _post(client, name, data)
    assert r.status_code == 400, r.text
    assert expected in r.json()["detail"]


def test_extract_requires_api_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(bm, "API_KEY", "secret")
    assert _post(client, "a.pdf", _pdf("hi there")).status_code == 401


def test_extract_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(bm, "MAX_UPLOAD_BYTES", 1024)
    assert _post(client, "big.pdf", b"0" * (200 * 1024)).status_code == 413


def test_frontend_offers_pdf_and_docx(client):
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'accept=".pdf,.docx,' in html
    assert "/extract/text" in html
