"""
Unit tests for MarkdownParser and all three chunking strategies.
"""

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.chunking_strategies import (  # noqa: E402
    FixedSizeChunking,
    MarkdownAwareChunking,
    RecursiveChunking,
    get_chunking_strategy,
)
from app.services.markdown_parser import MarkdownParser  # noqa: E402


SAMPLE_MARKDOWN = """# Introduction

This is the intro paragraph explaining RAG vector visualisation.

## Architecture

```python
# Not a markdown heading
def hello():
    return "world"
```

- FastAPI backend
- React frontend
"""


def test_markdown_parser_preserves_blocks_and_code_fences() -> None:
    parser = MarkdownParser()
    blocks = parser.parse(SAMPLE_MARKDOWN)

    types = [b.content_type for b in blocks]
    assert types == ["heading", "paragraph", "heading", "code", "list"]

    code_block = blocks[3]
    assert code_block.heading == "Architecture"
    assert "# Not a markdown heading" in code_block.text
    assert code_block.start_line == 7
    assert code_block.end_line == 11

    list_block = blocks[4]
    assert list_block.heading == "Architecture"
    assert list_block.start_line == 13
    assert list_block.end_line == 14


def test_markdown_aware_chunking_keeps_short_sections() -> None:
    strategy = MarkdownAwareChunking(min_tokens=100, max_tokens=800, overlap=20)
    chunks = strategy.chunk(SAMPLE_MARKDOWN)

    assert len(chunks) == 2
    assert chunks[0]["heading"] == "Introduction"
    assert chunks[1]["heading"] == "Architecture"
    assert chunks[0]["chunking_strategy"] == "markdown_aware"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1


def test_fixed_size_chunking_splits_with_overlap_and_line_numbers() -> None:
    long_text = "# Section One\n\n" + ("word " * 120) + "\n\n## Section Two\n\n" + ("term " * 120)
    strategy = FixedSizeChunking(min_tokens=20, max_tokens=60, overlap=15)
    chunks = strategy.chunk(long_text)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == idx
        assert chunk["chunking_strategy"] == "fixed_size"
        assert 1 <= chunk["start_line"] <= chunk["end_line"]
        assert chunk["text"]


def test_recursive_chunking_splits_oversized_and_merges_small() -> None:
    oversized_para = " ".join(f"Sentence number {i} explains vector search." for i in range(40))
    doc = f"# Small\n\nTiny note.\n\n## Big Section\n\n{oversized_para}"

    strategy = RecursiveChunking(min_tokens=30, max_tokens=60, overlap=10)
    chunks = strategy.chunk(doc)

    assert len(chunks) >= 3
    assert all(c["token_count"] <= 60 for c in chunks)
    assert all(c["chunking_strategy"] == "markdown_recursive" for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_empty_markdown_returns_no_chunks() -> None:
    for name in ("fixed_size", "markdown_aware", "markdown_recursive"):
        strategy = get_chunking_strategy(name)
        assert strategy.chunk("   \n\n  ") == []


def test_unknown_strategy_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        get_chunking_strategy("invalid_strategy")
