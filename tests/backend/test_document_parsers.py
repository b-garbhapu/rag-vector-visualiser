"""
Unit tests for multi-format document parsers (.txt, .html, .docx, .pdf)
normalizing uploaded files into clean Markdown text.
"""

from io import BytesIO
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.document_parsers import DocumentParseError, extract_markdown  # noqa: E402


def test_extract_txt_normalizes_newlines() -> None:
    raw = b"Line one\r\nLine two\rLine three"
    result = extract_markdown("txt", raw)
    assert result == "Line one\nLine two\nLine three"


def test_extract_html_preserves_structure_and_strips_noise() -> None:
    html = b"""
    <html>
      <head><style>.x{color:red}</style></head>
      <body>
        <nav>Skip me</nav>
        <h1>Overview</h1>
        <p>Hello <b>world</b>.</p>
        <ul><li>Alpha</li><li>Beta</li></ul>
        <pre><code>print(42)</code></pre>
        <table>
          <tr><th>Name</th><th>Score</th></tr>
          <tr><td>RAG</td><td>0.95</td></tr>
        </table>
        <script>alert('bad')</script>
      </body>
    </html>
    """
    md = extract_markdown("html", html)
    assert "# Overview" in md
    assert "Hello world." in md
    assert "- Alpha" in md and "- Beta" in md
    assert "print(42)" in md
    assert "| Name | Score |" in md
    assert "| RAG | 0.95 |" in md
    assert "Skip me" not in md
    assert "alert" not in md


def test_extract_docx_preserves_headings_lists_and_tables_in_order() -> None:
    from docx import Document

    doc = Document()
    doc.add_heading("Project Guide", level=1)
    doc.add_paragraph("Introduction paragraph.")
    doc.add_paragraph("First bullet", style="List Bullet")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Key"
    table.rows[0].cells[1].text = "Value"
    table.rows[1].cells[0].text = "Backend"
    table.rows[1].cells[1].text = "FastAPI"

    buf = BytesIO()
    doc.save(buf)

    md = extract_markdown("docx", buf.getvalue())
    assert "# Project Guide" in md
    assert "Introduction paragraph." in md
    assert "- First bullet" in md
    assert "| Key | Value |" in md
    assert "| Backend | FastAPI |" in md
    # Ensure heading appears before table
    assert md.index("# Project Guide") < md.index("| Key | Value |")


def test_extract_pdf_text_and_rejects_empty_pdf() -> None:
    import pymupdf

    # PDF with text
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Semantic Search Overview\n\nVector embeddings encode meaning.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    md = extract_markdown("pdf", pdf_bytes)
    assert "Semantic Search Overview" in md
    assert "Vector embeddings encode meaning." in md

    # Empty / scanned-like PDF
    empty_pdf = pymupdf.open()
    empty_pdf.new_page()
    empty_bytes = empty_pdf.tobytes()
    empty_pdf.close()

    with pytest.raises(DocumentParseError, match="no extractable text"):
        extract_markdown("pdf", empty_bytes)
