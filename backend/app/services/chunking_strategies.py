"""
Chunking strategies for splitting Markdown documents into searchable chunks.
Supports fixed_size, markdown_aware, and markdown_recursive strategies.
"""

from dataclasses import dataclass, asdict
import re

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


STRATEGY_REGISTRY: dict[str, type[ChunkingStrategy]] = {
    "fixed_size": FixedSizeChunking,
    "markdown_aware": MarkdownAwareChunking,
    "markdown_recursive": RecursiveChunking,
}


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
