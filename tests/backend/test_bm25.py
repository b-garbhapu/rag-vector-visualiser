"""
Unit tests for pure-Python Okapi BM25 keyword scorer and score normalization.
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.bm25 import compute_bm25_scores, normalize_scores, tokenize  # noqa: E402


def test_tokenize_preserves_technical_identifiers() -> None:
    tokens = tokenize("Tune hnsw:search_ef on doc-2b24bb for RAG!")
    assert "hnsw:search_ef" in tokens
    assert "doc-2b24bb" in tokens
    assert "rag" in tokens


def test_bm25_ranks_exact_keyword_match_first() -> None:
    docs = [
        "Harry plays Quidditch and flies on a broomstick.",
        "Configure hnsw:search_ef to tune recall vs latency in ChromaDB.",
        "Semantic search compares embeddings using cosine similarity.",
    ]
    scores = compute_bm25_scores("hnsw:search_ef recall", docs)
    assert len(scores) == 3
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]

    norm = normalize_scores(scores)
    assert norm[1] == 1.0
    assert all(0.0 <= s <= 1.0 for s in norm)


def test_bm25_handles_empty_inputs() -> None:
    assert compute_bm25_scores("hello", []) == []
    assert compute_bm25_scores("", ["some doc"]) == [0.0]
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]
