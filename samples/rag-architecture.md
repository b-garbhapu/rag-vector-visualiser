# RAG Architecture Overview

Retrieval-Augmented Generation (RAG) combines a **retriever** that finds relevant context from your own documents with a **generator** (an LLM) that writes a grounded answer.

## Core Pipeline Stages

1. **Ingestion:** Read source files such as Markdown, validate encoding, and extract structured text.
2. **Chunking:** Split long documents into smaller passages so each vector represents a focused idea.
3. **Embedding:** Convert each chunk into a high-dimensional numerical vector using an embedding model.
4. **Vector Storage:** Persist vectors alongside metadata (`document_id`, `heading`, `start_line`, `end_line`).
5. **Retrieval:** Embed the user's question and find the nearest document vectors using cosine similarity.

## Example Similarity Helper

```python
import math

def cosine_similarity(a: list[float], b: list[float]) -> float:
    # Compute dot product divided by vector magnitudes
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
```

## Why Metadata Matters

Without line numbers and headings, retrieved chunks feel like disconnected snippets. Preserving source metadata lets you jump straight back to the exact section of the original file.
