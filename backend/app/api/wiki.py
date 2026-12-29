"""
Local JSON-backed Mini-Wiki glossary endpoints for RAG terminology and strategies.
Persists entries under storage/wiki_terms.json and auto-seeds defaults on first access.
"""

import json
import logging
from pathlib import Path
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/wiki", tags=["wiki"])

WikiCategory = Literal["strategy", "algorithm", "concept", "parameter"]


class WikiTermItem(BaseModel):
    """A single Mini-Wiki glossary entry."""

    key: str
    label: str = Field(min_length=1, max_length=80)
    category: WikiCategory = "concept"
    summary: str = Field(min_length=1, max_length=1000)
    tip: str = Field(default="", max_length=500)
    aliases: list[str] = Field(default_factory=list)


class WikiTermUpsertRequest(BaseModel):
    """Payload to create or update a Mini-Wiki term."""

    label: str = Field(min_length=1, max_length=80)
    category: WikiCategory = "concept"
    summary: str = Field(min_length=1, max_length=1000)
    tip: str = Field(default="", max_length=500)
    aliases: list[str] = Field(default_factory=list)


class WikiTermsResponse(BaseModel):
    """Response schema listing all Mini-Wiki terms."""

    terms: list[WikiTermItem]
    total: int


DEFAULT_WIKI_TERMS: list[dict] = [
    {
        "key": "markdown_recursive",
        "label": "markdown_recursive",
        "category": "strategy",
        "summary": "Default strategy. Respects Markdown headings, paragraphs, and code blocks first, merges tiny sections, and recursively splits oversized sections by sentence and then token window.",
        "tip": "Best general-purpose starting point for well-structured Markdown docs.",
        "aliases": ["recursive"],
    },
    {
        "key": "markdown_aware",
        "label": "markdown_aware",
        "category": "strategy",
        "summary": "Splits strictly on Markdown structure (new headings start new chunks) and groups consecutive blocks until max_tokens is reached.",
        "tip": "Great when each heading already represents a clean, self-contained topic.",
        "aliases": [],
    },
    {
        "key": "fixed_size",
        "label": "fixed_size",
        "category": "strategy",
        "summary": "Slices text into fixed token-budget windows with configurable overlap, ignoring document structure (preferring nearby newlines or spaces).",
        "tip": "Useful as a simple baseline in Experiments or for unstructured text dumps.",
        "aliases": ["fixed-size"],
    },
    {
        "key": "sentence_window",
        "label": "sentence_window",
        "category": "strategy",
        "summary": "Groups complete sentences up to max_tokens and overlaps by trailing sentences that fit inside the overlap budget — never cutting mid-sentence.",
        "tip": "Strong choice for prose, books, articles, and transcripts.",
        "aliases": ["sentence window"],
    },
    {
        "key": "contextual_headers",
        "label": "contextual_headers",
        "category": "strategy",
        "summary": "Tracks the full Markdown heading hierarchy (H1 > H2 > H3) and prepends [Context: ...] to every chunk before embedding.",
        "tip": "Fixes 'lost context' when a chunk refers to 'it', 'this chapter', or 'the method' without repeating the title.",
        "aliases": ["contextual headers"],
    },
    {
        "key": "parent_child",
        "label": "parent_child",
        "category": "strategy",
        "summary": "Hierarchical splitting: groups the document into larger parent sections first, then splits each into smaller child chunks (~max_tokens / 3) labeled with their parent heading.",
        "tip": "Smaller child chunks produce sharper vector matches while retaining a clear link to their parent section.",
        "aliases": ["parent-child", "hierarchical"],
    },
    {
        "key": "semantic",
        "label": "semantic",
        "category": "strategy",
        "summary": "Embeds consecutive sentences with your local Ollama embedding model and splits wherever cosine similarity drops sharply (below the 25th percentile) — detecting topic shifts.",
        "tip": "Best for mixed-topic prose where headings are missing or inconsistent. Compare against markdown_recursive in Experiments!",
        "aliases": ["semantic chunking", "topic-shift"],
    },
    {
        "key": "utf8",
        "label": "UTF-8",
        "category": "concept",
        "summary": "Standard text encoding that supports English, accented characters, emojis, and non-Latin scripts consistently across operating systems.",
        "tip": "Validating UTF-8 on upload prevents garbled text from entering embeddings.",
        "aliases": ["utf-8", "utf8"],
    },
    {
        "key": "chunk_overlap",
        "label": "Overlap",
        "category": "parameter",
        "summary": "Number of tokens repeated between the end of one chunk and the start of the next so ideas spanning a boundary stay intact.",
        "tip": "Typically 10–20% of max_tokens. Too much overlap creates duplicate retrieval hits.",
        "aliases": ["overlap"],
    },
    {
        "key": "embedding",
        "label": "Embedding Vector",
        "category": "concept",
        "summary": "A fixed-length list of floating-point numbers (e.g. 768 floats) produced by a neural model that encodes the semantic meaning of text.",
        "tip": "Two texts with similar meaning produce vectors pointing in nearly the same direction.",
        "aliases": ["embedding", "embeddings", "vector space"],
    },
    {
        "key": "cosine_similarity",
        "label": "Cosine Similarity",
        "category": "algorithm",
        "summary": "Measures the angle between two vectors ignoring their length: 1.0 means identical direction (very similar), 0.0 means unrelated, -1.0 means opposite.",
        "tip": "Always computed on original high-dimensional vectors — never on 2D/3D plot coordinates.",
        "aliases": ["cosine similarity", "cosine distance", "cosine"],
    },
    {
        "key": "exact_scan",
        "label": "Exact Full Scan",
        "category": "algorithm",
        "summary": "Compares the query vector against 100% of stored vectors using matrix math (NumPy). Guaranteed exact Top-K ranking.",
        "tip": "Very fast up to ~10k chunks and ideal as ground truth when comparing against HNSW.",
        "aliases": ["exact scan", "exact brute-force", "brute-force"],
    },
    {
        "key": "hnsw",
        "label": "HNSW",
        "category": "algorithm",
        "summary": "Hierarchical Navigable Small World — a multi-layer proximity graph used by ChromaDB to jump quickly toward the nearest vectors without scanning every chunk.",
        "tip": "Scales dramatically better for huge datasets; tiny chance of approximate results on borderline ties.",
        "aliases": ["hnsw"],
    },
    {
        "key": "search_ef",
        "label": "hnsw:search_ef",
        "category": "parameter",
        "summary": "How many candidate neighbours HNSW explores during a query. Higher values explore more of the graph for better recall (closer to exact NumPy) at slightly higher latency.",
        "tip": "Adjustable in Settings when ChromaDB is selected.",
        "aliases": ["search_ef"],
    },
    {
        "key": "construction_ef",
        "label": "hnsw:construction_ef",
        "category": "parameter",
        "summary": "How carefully HNSW searches for best neighbours while building the graph during insert. Higher values improve index quality but slow down indexing.",
        "tip": "Applied when creating new Chroma collections.",
        "aliases": ["construction_ef"],
    },
    {
        "key": "hnsw_m",
        "label": "hnsw:M",
        "category": "parameter",
        "summary": "Maximum number of graph edges (links) each vector stores to nearby vectors. Higher M improves recall at the cost of extra RAM and disk.",
        "tip": "Default is 16; 32 is common for higher-recall indexes.",
        "aliases": ["hnsw:m"],
    },
    {
        "key": "pca",
        "label": "PCA",
        "category": "algorithm",
        "summary": "Principal Component Analysis — a fast, deterministic linear method that projects high-D vectors onto the 2 or 3 axes explaining the most variance.",
        "tip": "Stable, fast, and supports exact .transform() for projecting new queries.",
        "aliases": ["pca"],
    },
    {
        "key": "umap",
        "label": "UMAP",
        "category": "algorithm",
        "summary": "Uniform Manifold Approximation and Projection — a non-linear method that preserves local neighbourhoods so topic clusters often look sharper than PCA.",
        "tip": "Great for exploring semantic clusters; cached as a .joblib model so queries map into the same space.",
        "aliases": ["umap"],
    },
    {
        "key": "kmeans",
        "label": "K-means",
        "category": "algorithm",
        "summary": "Unsupervised clustering algorithm that groups similar vectors into K colour-coded clusters based on distance in L2-normalized high-D space.",
        "tip": "Running K-means on original high-D vectors keeps cluster quality accurate even if 2D/3D points overlap.",
        "aliases": ["k-means", "kmeans"],
    },
    {
        "key": "top_k",
        "label": "Top-K",
        "category": "parameter",
        "summary": "Maximum number of highest-scoring document chunks returned by similarity search and passed as context to the LLM.",
        "tip": "Higher K gives more context but can introduce noise or push past an LLM's focus window.",
        "aliases": ["top-k", "top_k"],
    },
    {
        "key": "citation_grounding",
        "label": "[N] Grounding",
        "category": "concept",
        "summary": "Prompting the LLM to cite retrieved chunks as [1], [2], etc., then validating every citation index against the actual retrieved list.",
        "tip": "Prevents fabricated sources and lets you audit every claim against the original chunk.",
        "aliases": ["citations", "[n] citations", "citation"],
    },
    {
        "key": "jaccard_similarity",
        "label": "Jaccard Overlap",
        "category": "algorithm",
        "summary": "Measures how much two Top-K result sets share: |A ∩ B| ÷ |A ∪ B| (shared chunks ÷ total unique chunks across both sets), from 0% (no overlap) to 100% (identical sets).",
        "tip": "Ignores ranking order and scores — use MRR or NDCG in RAG Evals when order matters too.",
        "aliases": ["jaccard", "jaccard similarity", "jaccard overlap", "top-k overlap"],
    },
]


def _wiki_path() -> Path:
    return Path(settings.storage_dir).resolve() / "wiki_terms.json"


def _normalize_key(raw_key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_key.strip().lower()).strip("_")
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Term key must contain alphanumeric characters.",
        )
    return cleaned


def _load_terms() -> list[WikiTermItem]:
    path = _wiki_path()
    if not path.exists():
        _save_terms([WikiTermItem(**item) for item in DEFAULT_WIKI_TERMS])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("wiki_terms.json must contain a list")
        return [WikiTermItem(**item) for item in raw]
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read %s (%s); falling back to defaults.", path, exc)
        return [WikiTermItem(**item) for item in DEFAULT_WIKI_TERMS]


def _save_terms(terms: list[WikiTermItem]) -> None:
    path = _wiki_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([t.model_dump() for t in terms], indent=2),
        encoding="utf-8",
    )


def _sorted(terms: list[WikiTermItem]) -> list[WikiTermItem]:
    order = {"strategy": 0, "algorithm": 1, "concept": 2, "parameter": 3}
    return sorted(terms, key=lambda t: (order.get(t.category, 9), t.label.lower()))


@router.get("", response_model=WikiTermsResponse)
async def list_wiki_terms() -> WikiTermsResponse:
    """List all Mini-Wiki terms stored locally."""
    terms = _sorted(_load_terms())
    return WikiTermsResponse(terms=terms, total=len(terms))


@router.put("/{term_key}", response_model=WikiTermItem)
async def upsert_wiki_term(
    term_key: str,
    payload: WikiTermUpsertRequest,
) -> WikiTermItem:
    """Create or update a Mini-Wiki glossary term."""
    key = _normalize_key(term_key)
    cleaned_aliases = [a.strip() for a in payload.aliases if a.strip()]
    entry = WikiTermItem(
        key=key,
        label=payload.label.strip(),
        category=payload.category,
        summary=payload.summary.strip(),
        tip=payload.tip.strip(),
        aliases=cleaned_aliases,
    )

    terms = _load_terms()
    updated = [t for t in terms if t.key != key]
    updated.append(entry)
    _save_terms(_sorted(updated))
    return entry


@router.delete("/{term_key}")
async def delete_wiki_term(term_key: str) -> dict[str, bool | str]:
    """Delete a Mini-Wiki term by key."""
    key = _normalize_key(term_key)
    terms = _load_terms()
    remaining = [t for t in terms if t.key != key]
    if len(remaining) == len(terms):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Wiki term '{key}' not found.",
        )
    _save_terms(_sorted(remaining))
    return {"deleted": True, "key": key}


@router.post("/reset", response_model=WikiTermsResponse)
async def reset_wiki_terms() -> WikiTermsResponse:
    """Reset the Mini-Wiki glossary back to the built-in defaults."""
    defaults = _sorted([WikiTermItem(**item) for item in DEFAULT_WIKI_TERMS])
    _save_terms(defaults)
    return WikiTermsResponse(terms=defaults, total=len(defaults))
