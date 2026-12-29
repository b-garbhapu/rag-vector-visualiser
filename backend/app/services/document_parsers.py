"""
Format-specific document parsers that normalize uploaded files into clean Markdown text
so every supported format flows through the same chunking, embedding, and search pipeline.

Supported formats: .md, .txt, .html, .htm, .docx, .pdf
"""

from io import BytesIO
import logging
import re

logger = logging.getLogger(__name__)


class DocumentParseError(ValueError):
    """Raised when an uploaded file cannot be parsed into readable text."""


def _decode_utf8(raw_bytes: bytes, label: str) -> str:
    try:
        return raw_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(f"{label} must be valid UTF-8 text.") from exc


def _table_rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    cleaned = [
        [cell.replace("\n", " ").replace("|", "\\|").strip() for cell in row]
        for row in rows
    ]
    col_count = max(len(r) for r in cleaned)
    if col_count == 0:
        return ""
    padded = [r + [""] * (col_count - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def parse_html_to_markdown(raw_bytes: bytes) -> str:
    """Convert semantic HTML to clean Markdown, stripping scripts/nav/footer boilerplate."""
    from bs4 import BeautifulSoup, Tag

    html = _decode_utf8(raw_bytes, "HTML file")
    soup = BeautifulSoup(html, "html.parser")

    for noise in soup.select("script, style, noscript, nav, footer, header, svg"):
        noise.decompose()

    root = soup.body if soup.body else soup
    parts: list[str] = []

    def walk(node) -> None:
        if not isinstance(node, Tag):
            return
        name = node.name.lower()

        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(name[1])
            text = node.get_text(" ", strip=True)
            if text:
                parts.append(f"{'#' * level} {text}")
            return

        if name == "pre":
            code = node.get_text()
            if code.strip():
                parts.append(f"```\n{code.rstrip()}\n```")
            return

        if name == "table":
            rows: list[list[str]] = []
            for tr in node.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)
            md_table = _table_rows_to_markdown(rows)
            if md_table:
                parts.append(md_table)
            return

        if name in ("ul", "ol"):
            lines: list[str] = []
            for idx, li in enumerate(node.find_all("li", recursive=False), start=1):
                item_text = li.get_text(" ", strip=True)
                if item_text:
                    prefix = f"{idx}." if name == "ol" else "-"
                    lines.append(f"{prefix} {item_text}")
            if lines:
                parts.append("\n".join(lines))
            return

        if name in ("p", "blockquote"):
            text = re.sub(r"\s+([.,!?;:])", r"\1", node.get_text(" ", strip=True))
            if text:
                parts.append(f"> {text}" if name == "blockquote" else text)
            return

        for child in node.children:
            walk(child)

    walk(root)
    result = "\n\n".join(parts).strip()
    if not result:
        # Fallback for plain HTML without semantic tags
        result = re.sub(r"\n{3,}", "\n\n", root.get_text("\n", strip=True)).strip()
    return result


def parse_docx_to_markdown(raw_bytes: bytes) -> str:
    """Parse a Word (.docx) file into Markdown, preserving headings, lists, and tables in order."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(BytesIO(raw_bytes))
    except Exception as exc:
        raise DocumentParseError(f"Could not read DOCX file: {exc}") from exc

    parts: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").strip().lower() if para.style else ""
            if style_name == "title":
                parts.append(f"# {text}")
            elif style_name.startswith("heading"):
                match = re.search(r"(\d+)", style_name)
                level = max(1, min(6, int(match.group(1)))) if match else 2
                parts.append(f"{'#' * level} {text}")
            elif "bullet" in style_name:
                parts.append(f"- {text}")
            elif "number" in style_name:
                parts.append(f"1. {text}")
            else:
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            md_table = _table_rows_to_markdown(rows)
            if md_table:
                parts.append(md_table)

    return "\n\n".join(parts).strip()


def parse_pdf_to_markdown(raw_bytes: bytes) -> str:
    """
    Parse a PDF file into Markdown using PyMuPDF.
    Prefers pymupdf4llm for layout-aware headings/tables and falls back to page text.
    """
    import pymupdf

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentParseError(f"Could not read PDF file: {exc}") from exc

    try:
        markdown_text = ""
        try:
            import pymupdf4llm

            markdown_text = str(pymupdf4llm.to_markdown(doc)).strip()
        except Exception as exc:
            logger.warning("pymupdf4llm extraction failed (%s); falling back to plain page text.", exc)

        if not markdown_text:
            pages: list[str] = []
            for page_idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append(f"## Page {page_idx}\n\n{page_text}")
            markdown_text = "\n\n".join(pages).strip()

        if not markdown_text:
            raise DocumentParseError(
                "PDF contains no extractable text (it may be scanned images — OCR is not enabled)."
            )
        return markdown_text
    finally:
        doc.close()


def extract_markdown(extension: str, raw_bytes: bytes) -> str:
    """Normalize any supported uploaded file into clean Markdown text."""
    ext = extension.lower().lstrip(".")
    if ext in ("md", "txt"):
        return _decode_utf8(raw_bytes, f".{ext.upper()} file")
    if ext in ("html", "htm"):
        return parse_html_to_markdown(raw_bytes)
    if ext == "docx":
        return parse_docx_to_markdown(raw_bytes)
    if ext == "pdf":
        return parse_pdf_to_markdown(raw_bytes)
    raise DocumentParseError(f"Unsupported file type '.{ext}'.")
