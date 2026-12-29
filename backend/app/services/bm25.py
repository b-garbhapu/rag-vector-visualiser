"""
Lightweight pure-Python Okapi BM25 keyword scorer for Hybrid Search.
Zero external dependencies — operates directly on stored chunk text.
"""

from collections import Counter
import math
import re

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_:-]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving identifiers like hnsw:search_ef or doc-2b24bb."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def compute_bm25_scores(
    query: str,
    documents: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """
    Compute Okapi BM25 scores for each document against query.
    Returns raw non-negative scores aligned 1:1 with `documents`.
    """
    if not documents:
        return []

    query_terms = tokenize(query)
    if not query_terms:
        return [0.0] * len(documents)

    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    avgdl = sum(doc_lengths) / len(tokenized_docs) if tokenized_docs else 0.0
    if avgdl == 0.0:
        return [0.0] * len(documents)

    n_docs = len(tokenized_docs)
    doc_counters = [Counter(tokens) for tokens in tokenized_docs]

    # Document frequency for each unique query term
    df: dict[str, int] = {}
    for term in set(query_terms):
        df[term] = sum(1 for counter in doc_counters if counter.get(term, 0) > 0)

    # Standard Robertson-Sparck Jones IDF with +1 smoothing to keep scores >= 0
    idf: dict[str, float] = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }

    scores: list[float] = []
    for idx, counter in enumerate(doc_counters):
        dl = doc_lengths[idx]
        score = 0.0
        for term in query_terms:
            tf = counter.get(term, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf[term] * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)

    return scores


def normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize non-negative BM25 scores into [0.0, 1.0]."""
    if not scores:
        return []
    max_score = max(scores)
    if max_score <= 0.0:
        return [0.0] * len(scores)
    return [s / max_score for s in scores]
