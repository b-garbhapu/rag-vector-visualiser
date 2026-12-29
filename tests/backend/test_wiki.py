"""
Tests for the local JSON-backed Mini-Wiki glossary API (/api/wiki).
"""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402


def test_wiki_seed_upsert_delete_and_reset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    client = TestClient(app)

    # Auto-seeds defaults
    initial = client.get("/api/wiki")
    assert initial.status_code == 200
    body = initial.json()
    assert body["total"] >= 15
    assert any(t["key"] == "markdown_recursive" for t in body["terms"])

    # Upsert custom term
    created = client.put(
        "/api/wiki/reranking",
        json={
            "label": "Reranking",
            "category": "algorithm",
            "summary": "Re-scores retrieved chunks using a cross-encoder for sharper top results.",
            "tip": "Often boosts precision on top-3 results.",
            "aliases": ["rerank", "reranker"],
        },
    )
    assert created.status_code == 200
    assert created.json()["key"] == "reranking"
    assert created.json()["aliases"] == ["rerank", "reranker"]

    after_create = client.get("/api/wiki").json()
    assert any(t["key"] == "reranking" for t in after_create["terms"])

    # Delete custom term
    deleted = client.delete("/api/wiki/reranking")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    missing = client.delete("/api/wiki/does_not_exist")
    assert missing.status_code == 404

    # Reset restores defaults cleanly
    reset_res = client.post("/api/wiki/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["total"] == body["total"]
