"""
Chunking strategies for splitting Markdown documents into searchable chunks.
Supports fixed_size, markdown_aware, markdown_recursive, sentence_window,
contextual_headers, and parent_child strategies.
"""

from dataclasses import dataclass, asdict
import re

import numpy as np

from app.services.markdown_parser import MarkdownParser, ParsedBlock


def estimate_tokens(text: str) -> int:
    """Approximate token count using word and character heuristics."""
    if not text.strip():
        return 0
    return max(len(text.split()), len(text) // 4)


@dataclass
class TextChunk:
    """Standardized chunk output produced by all chunking strategies."""

    chunk_index: int
    text: str
    heading: str
    start_line: int
    end_line: int
    token_count: int
    chunking_strategy: str

    def to_dict(self) -> dict:
        return asdict(self)


class ChunkingStrategy:
    """Base class for document chunking strategies."""

    name: str = "base"

    def __init__(self, min_tokens: int = 100, max_tokens: int = 800, overlap: int = 120):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap = overlap

    def chunk(self, markdown_content: str) -> list[dict]:
        """Split markdown content into a list of standardized chunk dictionaries."""
        raise NotImplementedError


def _line_for_offset(text: str, char_offset: int) -> int:
    """Return 1-based line number for a character offset in text."""
    return text.count("\n", 0, max(0, char_offset)) + 1


def _latest_heading_before(text: str, char_offset: int) -> str:
    """Find the most recent Markdown heading at or before char_offset."""
    snippet = text[:char_offset]
    headings = re.findall(r"^#{1,6}\s+(.+)$", snippet, flags=re.MULTILINE)
    return headings[-1].strip() if headings else ""


class FixedSizeChunking(ChunkingStrategy):
    """Splits text into fixed token-budget windows with configurable overlap."""

    name = "fixed_size"

    def __init__(
        self,
        min_tokens: int = 100,
        max_tokens: int = 800,
        overlap: int = 120,
        chars_per_token: int = 4,
    ):
        super().__init__(min_tokens, max_tokens, overlap)
        self.chars_per_token = chars_per_token

    def chunk(self, markdown_content: str) -> list[dict]:
        if not markdown_content.strip():
            return []

        max_chars = self.max_tokens * self.chars_per_token
        overlap_chars = self.overlap * self.chars_per_token
        step_min = max(1, max_chars - overlap_chars)

        chunks: list[TextChunk] = []
        pos = 0
        length = len(markdown_content)

        while pos < length:
            raw_end = min(pos + max_chars, length)
            end = self._find_clean_end(markdown_content, pos, raw_end) if raw_end < length else length
            slice_text = markdown_content[pos:end].strip()

            if slice_text:
                start_line = _line_for_offset(markdown_content, pos)
                end_line = _line_for_offset(markdown_content, max(pos, end - 1))
                heading = _latest_heading_before(markdown_content, end)
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        text=slice_text,
                        heading=heading,
                        start_line=start_line,
                        end_line=end_line,
                        token_count=estimate_tokens(slice_text),
                        chunking_strategy=self.name,
                    )
                )

            if end >= length:
                break

            next_pos = max(pos + 1, end - overlap_chars)
            if next_pos <= pos:
                next_pos = pos + step_min
            pos = next_pos

        return [c.to_dict() for c in chunks]

    @staticmethod
    def _find_clean_end(text: str, start: int, raw_end: int) -> int:
        """Prefer splitting on a newline or space near raw_end."""
        search_from = start + max(1, (raw_end - start) // 2)
        for sep in ("\n\n", "\n", ". ", " "):
            idx = text.rfind(sep, search_from, raw_end)
            if idx > start:
                return idx + len(sep)
        return raw_end


class MarkdownAwareChunking(ChunkingStrategy):
    """Groups parsed Markdown blocks under their headings up to max_tokens."""

    name = "markdown_aware"

    def __init__(self, min_tokens: int = 100, max_tokens: int = 800, overlap: int = 120):
        super().__init__(min_tokens, max_tokens, overlap)
        self.parser = MarkdownParser()

    def chunk(self, markdown_content: str) -> list[dict]:
        blocks = self.parser.parse(markdown_content)
        if not blocks:
            return []

        chunks: list[TextChunk] = []
        current_blocks: list[ParsedBlock] = []
        current_heading = ""

        def flush() -> None:
            if not current_blocks:
                return
            combined = "\n\n".join(b.text for b in current_blocks)
            heading = current_heading or next((b.heading for b in current_blocks if b.heading), "")
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    text=combined,
                    heading=heading,
                    start_line=current_blocks[0].start_line,
                    end_line=current_blocks[-1].end_line,
                    token_count=estimate_tokens(combined),
                    chunking_strategy=self.name,
                )
            )

        for block in blocks:
            # Start a new chunk when a new heading arrives and we already have body content
            if block.content_type == "heading" and current_blocks:
                flush()
                current_blocks = [block]
                current_heading = block.heading
                continue

            candidate = "\n\n".join([b.text for b in current_blocks] + [block.text])
            if current_blocks and estimate_tokens(candidate) > self.max_tokens:
                flush()
                current_blocks = [block]
                current_heading = block.heading
            else:
                if not current_blocks:
                    current_heading = block.heading
                current_blocks.append(block)

        flush()
        return [c.to_dict() for c in chunks]


class RecursiveChunking(ChunkingStrategy):
    """
    Markdown-aware recursive chunking (default strategy).
    Splits at Markdown sections first, merges undersized chunks, and recursively
    splits oversized chunks along paragraph, sentence, or token boundaries.
    """

    name = "markdown_recursive"

    def __init__(self, min_tokens: int = 100, max_tokens: int = 800, overlap: int = 120):
        super().__init__(min_tokens, max_tokens, overlap)
        self.markdown_chunker = MarkdownAwareChunking(min_tokens=min_tokens, max_tokens=max_tokens, overlap=overlap)
        self.fixed_chunker = FixedSizeChunking(min_tokens=min_tokens, max_tokens=max_tokens, overlap=overlap)

    def chunk(self, markdown_content: str) -> list[dict]:
        initial = self.markdown_chunker.chunk(markdown_content)
        if not initial:
            return []

        # Step 1: Split any oversized chunks recursively
        sized: list[dict] = []
        for item in initial:
            if item["token_count"] <= self.max_tokens:
                sized.append(item)
            else:
                sized.extend(self._split_oversized(item))

        # Step 2: Merge adjacent undersized chunks when combined size fits max_tokens
        merged: list[dict] = []
        for item in sized:
            if (
                merged
                and merged[-1]["token_count"] < self.min_tokens
                and estimate_tokens(merged[-1]["text"] + "\n\n" + item["text"]) <= self.max_tokens
            ):
                prev = merged[-1]
                combined_text = prev["text"] + "\n\n" + item["text"]
                merged[-1] = {
                    "text": combined_text,
                    "heading": prev["heading"] or item["heading"],
                    "start_line": prev["start_line"],
                    "end_line": item["end_line"],
                    "token_count": estimate_tokens(combined_text),
                }
            else:
                merged.append(item)

        return [
            TextChunk(
                chunk_index=idx,
                text=item["text"],
                heading=item["heading"],
                start_line=item["start_line"],
                end_line=item["end_line"],
                token_count=estimate_tokens(item["text"]),
                chunking_strategy=self.name,
            ).to_dict()
            for idx, item in enumerate(merged)
        ]

    def _split_oversized(self, item: dict) -> list[dict]:
        """Split an oversized chunk by sentences first, falling back to fixed-size."""
        text = item["text"]
        base_line = item["start_line"]
        heading = item["heading"]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) > 1:
            parts: list[dict] = []
            buf: list[str] = []
            for sentence in sentences:
                candidate = " ".join(buf + [sentence])
                if buf and estimate_tokens(candidate) > self.max_tokens:
                    joined = " ".join(buf)
                    if estimate_tokens(joined) <= self.max_tokens:
                        parts.append(
                            {
                                "text": joined,
                                "heading": heading,
                                "start_line": base_line,
                                "end_line": item["end_line"],
                                "token_count": estimate_tokens(joined),
                            }
                        )
                    else:
                        parts.extend(self._fallback_fixed(joined, heading, base_line))
                    buf = [sentence]
                else:
                    buf.append(sentence)
            if buf:
                joined = " ".join(buf)
                if estimate_tokens(joined) <= self.max_tokens:
                    parts.append(
                        {
                            "text": joined,
                            "heading": heading,
                            "start_line": base_line,
                            "end_line": item["end_line"],
                            "token_count": estimate_tokens(joined),
                        }
                    )
                else:
                    parts.extend(self._fallback_fixed(joined, heading, base_line))
            return parts

        return self._fallback_fixed(text, heading, base_line)

    def _fallback_fixed(self, text: str, heading: str, base_line: int) -> list[dict]:
        sub_chunks = self.fixed_chunker.chunk(text)
        return [
            {
                "text": sub["text"],
                "heading": sub["heading"] or heading,
                "start_line": base_line + sub["start_line"] - 1,
                "end_line": base_line + sub["end_line"] - 1,
                "token_count": sub["token_count"],
            }
            for sub in sub_chunks
        ]


class SentenceWindowChunking(ChunkingStrategy):
    """Groups whole sentences into sliding windows up to max_tokens with sentence overlap."""

    name = "sentence_window"

    def chunk(self, markdown_content: str) -> list[dict]:
        if not markdown_content.strip():
            return []

        sentences = [
            match.group(0).strip()
            for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|\n+|$)", markdown_content)
            if match.group(0).strip()
        ]
        if not sentences:
            return []

        # Track character offset of each sentence for accurate line numbers and headings
        spans: list[tuple[str, int, int]] = []
        cursor = 0
        for sentence in sentences:
            idx = markdown_content.find(sentence, cursor)
            if idx == -1:
                idx = cursor
            end_idx = idx + len(sentence)
            spans.append((sentence, idx, end_idx))
            cursor = end_idx

        chunks: list[TextChunk] = []
        start_idx = 0
        total = len(spans)

        while start_idx < total:
            buf: list[tuple[str, int, int]] = []
            end_idx = start_idx

            while end_idx < total:
                candidate = " ".join(s[0] for s in buf + [spans[end_idx]])
                if buf and estimate_tokens(candidate) > self.max_tokens:
                    break
                buf.append(spans[end_idx])
                end_idx += 1

            combined = " ".join(s[0] for s in buf)
            first_offset = buf[0][1]
            last_offset = max(first_offset, buf[-1][2] - 1)
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    text=combined,
                    heading=_latest_heading_before(markdown_content, last_offset),
                    start_line=_line_for_offset(markdown_content, first_offset),
                    end_line=_line_for_offset(markdown_content, last_offset),
                    token_count=estimate_tokens(combined),
                    chunking_strategy=self.name,
                )
            )

            if end_idx >= total:
                break

            # Step back by trailing sentences that fit inside the overlap token budget
            overlap_tokens = 0
            overlap_count = 0
            if self.overlap > 0 and len(buf) > 1:
                for sent_text, _, _ in reversed(buf[1:]):
                    sent_tokens = estimate_tokens(sent_text)
                    if overlap_count > 0 and overlap_tokens + sent_tokens > self.overlap:
                        break
                    overlap_tokens += sent_tokens
                    overlap_count += 1

            start_idx = max(start_idx + 1, end_idx - overlap_count)

        return [c.to_dict() for c in chunks]


class ContextualHeadersChunking(ChunkingStrategy):
    """
    Markdown-aware recursive chunking that prepends the full heading breadcrumb
    (e.g. 'H1 > H2 > H3') to every chunk so embeddings retain section context.
    """

    name = "contextual_headers"

    def __init__(self, min_tokens: int = 100, max_tokens: int = 800, overlap: int = 120):
        super().__init__(min_tokens, max_tokens, overlap)
        self.parser = MarkdownParser()

    def chunk(self, markdown_content: str) -> list[dict]:
        blocks = self.parser.parse(markdown_content)
        if not blocks:
            return []

        heading_stack: list[tuple[int, str]] = []
        sections: list[tuple[str, list[ParsedBlock]]] = []
        current_blocks: list[ParsedBlock] = []
        current_breadcrumb = ""

        def breadcrumb() -> str:
            return " > ".join(title for _, title in heading_stack)

        def flush_section() -> None:
            if current_blocks:
                sections.append((current_breadcrumb, list(current_blocks)))

        for block in blocks:
            if block.content_type == "heading":
                flush_section()
                current_blocks = []
                level = len(block.text) - len(block.text.lstrip("#"))
                level = max(1, min(6, level))
                title = block.heading or block.text.lstrip("#").strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_breadcrumb = breadcrumb()
                current_blocks.append(block)
                continue

            if not current_blocks:
                current_breadcrumb = breadcrumb()
            current_blocks.append(block)

        flush_section()

        chunks: list[TextChunk] = []
        for path, sec_blocks in sections:
            raw_text = "\n\n".join(b.text for b in sec_blocks)
            start_line = sec_blocks[0].start_line
            end_line = sec_blocks[-1].end_line
            prefix = f"[Context: {path}]\n\n" if path else ""
            budget = max(40, self.max_tokens - estimate_tokens(prefix))

            if estimate_tokens(raw_text) <= budget:
                final_text = f"{prefix}{raw_text}"
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        text=final_text,
                        heading=path,
                        start_line=start_line,
                        end_line=end_line,
                        token_count=estimate_tokens(final_text),
                        chunking_strategy=self.name,
                    )
                )
            else:
                sub_chunker = SentenceWindowChunking(
                    min_tokens=min(self.min_tokens, budget),
                    max_tokens=budget,
                    overlap=min(self.overlap, max(0, budget // 3)),
                )
                for sub in sub_chunker.chunk(raw_text):
                    final_text = f"{prefix}{sub['text']}"
                    chunks.append(
                        TextChunk(
                            chunk_index=len(chunks),
                            text=final_text,
                            heading=path,
                            start_line=start_line + sub["start_line"] - 1,
                            end_line=start_line + sub["end_line"] - 1,
                            token_count=estimate_tokens(final_text),
                            chunking_strategy=self.name,
                        )
                    )

        return [c.to_dict() for c in chunks]


class ParentChildChunking(ChunkingStrategy):
    """
    Hierarchical chunking: divides Markdown into larger parent sections first,
    then splits each section into smaller child chunks for sharper vector retrieval.
    """

    name = "parent_child"

    def __init__(self, min_tokens: int = 100, max_tokens: int = 800, overlap: int = 120):
        super().__init__(min_tokens, max_tokens, overlap)
        self.parent_chunker = MarkdownAwareChunking(
            min_tokens=min_tokens,
            max_tokens=max(max_tokens * 3, min_tokens * 4),
            overlap=0,
        )

    def chunk(self, markdown_content: str) -> list[dict]:
        parents = self.parent_chunker.chunk(markdown_content)
        if not parents:
            return []

        child_max = max(min(self.min_tokens, self.max_tokens), self.max_tokens // 3)
        child_max = max(40, child_max)
        child_overlap = min(self.overlap, max(0, child_max // 2))
        child_chunker = SentenceWindowChunking(
            min_tokens=min(self.min_tokens, child_max),
            max_tokens=child_max,
            overlap=child_overlap,
        )

        chunks: list[TextChunk] = []
        for parent in parents:
            parent_heading = parent["heading"] or f"Section {parent['chunk_index'] + 1}"
            children = child_chunker.chunk(parent["text"])
            if not children:
                continue

            total_children = len(children)
            for child_idx, child in enumerate(children, start=1):
                prefix = f"[Parent: {parent_heading}]\n\n"
                child_text = (
                    child["text"]
                    if child["text"].startswith(prefix)
                    else f"{prefix}{child['text']}"
                )
                label = (
                    f"{parent_heading} (child {child_idx}/{total_children})"
                    if total_children > 1
                    else parent_heading
                )
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        text=child_text,
                        heading=label,
                        start_line=parent["start_line"] + child["start_line"] - 1,
                        end_line=parent["start_line"] + child["end_line"] - 1,
                        token_count=estimate_tokens(child_text),
                        chunking_strategy=self.name,
                    )
                )

        return [c.to_dict() for c in chunks]


STRATEGY_REGISTRY: dict[str, type[ChunkingStrategy]] = {
    "fixed_size": FixedSizeChunking,
    "markdown_aware": MarkdownAwareChunking,
    "markdown_recursive": RecursiveChunking,
    "sentence_window": SentenceWindowChunking,
    "contextual_headers": ContextualHeadersChunking,
    "parent_child": ParentChildChunking,
}


def _extract_sentence_spans(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentences with (sentence_text, start_char, end_char) spans."""
    sentences = [
        match.group(0).strip()
        for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|\n+|$)", text)
        if match.group(0).strip()
    ]
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for sentence in sentences:
        idx = text.find(sentence, cursor)
        if idx == -1:
            idx = cursor
        end_idx = idx + len(sentence)
        spans.append((sentence, idx, end_idx))
        cursor = end_idx
    return spans


async def semantic_chunk_text(
    markdown_content: str,
    ollama,
    embedding_model: str,
    min_tokens: int = 100,
    max_tokens: int = 800,
    overlap: int = 120,
    breakpoint_percentile: float = 25.0,
) -> list[dict]:
    """
    Embedding-based semantic chunking:
    1. Splits text into sentences with character offsets.
    2. Embeds sentences in batches using the local Ollama embedding model.
    3. Computes cosine similarity between adjacent sentences.
    4. Inserts topic-shift splits at sharp similarity drops (below the given percentile)
       while respecting min_tokens and max_tokens.
    """
    if not markdown_content.strip():
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap < 0 or overlap >= max_tokens:
        raise ValueError("overlap must be non-negative and smaller than max_tokens")

    spans = _extract_sentence_spans(markdown_content)
    if not spans:
        return []
    if len(spans) == 1:
        sent_text, start_off, end_off = spans[0]
        return [
            TextChunk(
                chunk_index=0,
                text=sent_text,
                heading=_latest_heading_before(markdown_content, max(start_off, end_off - 1)),
                start_line=_line_for_offset(markdown_content, start_off),
                end_line=_line_for_offset(markdown_content, max(start_off, end_off - 1)),
                token_count=estimate_tokens(sent_text),
                chunking_strategy="semantic",
            ).to_dict()
        ]

    # Batch-embed all sentences in order
    batch_size = 32
    texts = [s[0] for s in spans]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(await ollama.embed_texts(embedding_model, texts[start : start + batch_size]))

    matrix = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    denom = norms[:-1] * norms[1:]
    dots = np.sum(matrix[:-1] * matrix[1:], axis=1)
    adjacent_sims = np.where(denom > 0, dots / denom, 0.0)

    threshold = float(np.percentile(adjacent_sims, breakpoint_percentile))
    has_variation = float(np.max(adjacent_sims)) - float(np.min(adjacent_sims)) > 1e-4

    chunks: list[TextChunk] = []
    buf: list[tuple[str, int, int]] = [spans[0]]

    def flush() -> None:
        if not buf:
            return
        combined = " ".join(s[0] for s in buf)
        first_off = buf[0][1]
        last_off = max(first_off, buf[-1][2] - 1)
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                text=combined,
                heading=_latest_heading_before(markdown_content, last_off),
                start_line=_line_for_offset(markdown_content, first_off),
                end_line=_line_for_offset(markdown_content, last_off),
                token_count=estimate_tokens(combined),
                chunking_strategy="semantic",
            )
        )

    for idx in range(1, len(spans)):
        next_span = spans[idx]
        sim_to_prev = float(adjacent_sims[idx - 1])
        current_text = " ".join(s[0] for s in buf)
        current_tokens = estimate_tokens(current_text)
        candidate_tokens = estimate_tokens(f"{current_text} {next_span[0]}")

        is_topic_shift = (
            has_variation
            and sim_to_prev <= threshold
            and current_tokens >= min_tokens
        )
        exceeds_max = candidate_tokens > max_tokens

        if is_topic_shift or exceeds_max:
            flush()
            buf = [next_span]
        else:
            buf.append(next_span)

    flush()
    return [c.to_dict() for c in chunks]


def get_chunking_strategy(
    strategy_name: str = "markdown_recursive",
    min_tokens: int = 100,
    max_tokens: int = 800,
    overlap: int = 120,
) -> ChunkingStrategy:
    """Instantiate a chunking strategy by name."""
    strategy_cls = STRATEGY_REGISTRY.get(strategy_name)
    if strategy_cls is None:
        supported = ", ".join(sorted(STRATEGY_REGISTRY))
        raise ValueError(f"Unknown chunking strategy '{strategy_name}'. Supported: {supported}")
    return strategy_cls(min_tokens=min_tokens, max_tokens=max_tokens, overlap=overlap)
