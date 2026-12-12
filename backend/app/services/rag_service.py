"""
Shared grounded RAG synthesis helpers used by both /api/generate and /api/experiments/compare.
"""

import re

from app.models.generation import CitationItem
from app.services.ollama_service import OllamaService

SYSTEM_PROMPT = (
    "You are a precise RAG assistant. Answer the user's question using ONLY the "
    "numbered context chunks provided below. Cite supporting chunks inline using "
    "square brackets like [1] or [2]. Never invent facts or citation numbers that "
    "do not appear in the provided context. If the context does not contain enough "
    "information to answer, state that clearly."
)

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def build_rag_context(items: list[CitationItem]) -> str:
    """Format retrieved chunks into numbered source blocks for the LLM prompt."""
    blocks: list[str] = []
    for item in items:
        location = f"{item.filename}"
        if item.heading:
            location += f" > {item.heading}"
        location += f" (Chunk #{item.chunk_index}, Lines {item.start_line}-{item.end_line})"
        blocks.append(f"[{item.citation_index}] Source: {location}\n{item.text}")
    return "\n\n---\n\n".join(blocks)


def extract_valid_cited_indices(answer: str, max_index: int) -> list[int]:
    """Return unique 1-based citation numbers actually present in the retrieved context."""
    seen: list[int] = []
    for match in CITATION_PATTERN.findall(answer):
        idx = int(match)
        if 1 <= idx <= max_index and idx not in seen:
            seen.append(idx)
    return seen


async def synthesize_grounded_answer(
    query: str,
    citations: list[CitationItem],
    llm_model: str,
    ollama: OllamaService,
) -> tuple[str, str, list[int]]:
    """Build context, call Ollama generate, and return (answer, context_used, cited_indices)."""
    context_used = build_rag_context(citations)
    prompt = f"Context:\n{context_used}\n\nQuestion:\n{query}\n\nAnswer:"
    answer = await ollama.generate_answer(
        model=llm_model,
        prompt=prompt,
        system=SYSTEM_PROMPT,
    )
    cited_indices = extract_valid_cited_indices(answer, len(citations))
    return answer, context_used, cited_indices
