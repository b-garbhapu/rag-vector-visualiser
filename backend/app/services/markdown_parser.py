"""
Markdown parsing service for extracting structured blocks from Markdown files.
Tracks headings, paragraphs, lists, fenced code blocks, and tables with 1-based line numbers.
"""

import re
from dataclasses import dataclass


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")


@dataclass
class ParsedBlock:
    """Represents a logical Markdown block with original source line numbers."""

    heading: str
    text: str
    start_line: int
    end_line: int
    content_type: str  # 'heading', 'paragraph', 'list', 'code', 'table'


class MarkdownParser:
    """Parser for Markdown files with accurate 1-based line number tracking."""

    def parse(self, markdown_content: str) -> list[ParsedBlock]:
        """Parse markdown content into logical blocks preserving headings and line ranges."""
        if not markdown_content.strip():
            return []

        lines = markdown_content.splitlines()
        blocks: list[ParsedBlock] = []

        current_heading = ""
        current_lines: list[str] = []
        current_start = 1
        current_type = "paragraph"
        in_code_fence = False

        def flush(end_line: int) -> None:
            if not current_lines:
                return
            text = "\n".join(current_lines).strip("\n")
            if text.strip():
                blocks.append(
                    ParsedBlock(
                        heading=current_heading,
                        text=text,
                        start_line=current_start,
                        end_line=end_line,
                        content_type=current_type,
                    )
                )

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Track fenced code blocks (``` or ~~~) so headings/blank lines inside code aren't split
            if stripped.startswith("```") or stripped.startswith("~~~"):
                if not in_code_fence:
                    flush(idx - 1)
                    in_code_fence = True
                    current_type = "code"
                    current_start = idx
                    current_lines = [line]
                else:
                    current_lines.append(line)
                    flush(idx)
                    in_code_fence = False
                    current_lines = []
                    current_type = "paragraph"
                continue

            if in_code_fence:
                current_lines.append(line)
                continue

            heading_match = HEADING_RE.match(stripped)
            if heading_match:
                flush(idx - 1)
                current_heading = heading_match.group(2).strip()
                current_type = "heading"
                current_start = idx
                current_lines = [line]
                flush(idx)
                current_lines = []
                current_type = "paragraph"
                continue

            if stripped == "":
                flush(idx - 1)
                current_lines = []
                current_type = "paragraph"
                continue

            if not current_lines:
                current_start = idx
                if LIST_ITEM_RE.match(line):
                    current_type = "list"
                elif stripped.startswith("|"):
                    current_type = "table"
                else:
                    current_type = "paragraph"

            current_lines.append(line)

        flush(len(lines))
        return blocks
