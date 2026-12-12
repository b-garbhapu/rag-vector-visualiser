"""
Document ingestion, validation, chunking, and local persistence service.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.models.document import ChunkItem, DocumentMetadata
from app.services.chunking_strategies import get_chunking_strategy

logger = logging.getLogger(__name__)


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails validation."""


class DocumentTooLargeError(ValueError):
    """Raised when an uploaded document exceeds size limits."""


class DocumentNotFoundError(FileNotFoundError):
    """Raised when a requested document_id does not exist."""


class DocumentService:
    """Handles Markdown upload validation, chunking, and local file/metadata storage."""

    def __init__(self, documents_dir: Path | None = None, metadata_dir: Path | None = None):
        self.documents_dir = Path(documents_dir or settings.documents_dir).resolve()
        self.metadata_dir = Path(metadata_dir or settings.metadata_dir).resolve()

    def _ensure_dirs(self) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def ingest_markdown(
        self,
        filename: str,
        raw_bytes: bytes,
        strategy: str = "markdown_recursive",
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        overlap: int | None = None,
    ) -> tuple[DocumentMetadata, list[ChunkItem]]:
        """Validate, chunk, and persist an uploaded Markdown file."""
        clean_name = Path(filename).name
        if not clean_name:
            raise DocumentValidationError("Filename cannot be empty.")

        ext = clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else ""
        if ext not in settings.ALLOWED_EXTENSIONS:
            allowed = ", ".join(f".{e}" for e in settings.ALLOWED_EXTENSIONS)
            raise DocumentValidationError(f"Unsupported file type '.{ext}'. Allowed: {allowed}")

        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        if len(raw_bytes) == 0:
            raise DocumentValidationError("Uploaded file is empty.")
        if len(raw_bytes) > max_bytes:
            raise DocumentTooLargeError(
                f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB} MB."
            )

        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentValidationError("File must be valid UTF-8 text.") from exc

        if not content.strip():
            raise DocumentValidationError("Uploaded Markdown file contains no readable text.")

        if len(content) > settings.MAX_DOCUMENT_CHARS:
            raise DocumentTooLargeError(
                f"Document exceeds maximum length of {settings.MAX_DOCUMENT_CHARS:,} characters."
            )

        min_tok = settings.MIN_CHUNK_TOKENS if min_tokens is None else min_tokens
        max_tok = settings.MAX_CHUNK_TOKENS if max_tokens is None else max_tokens
        ovl = settings.CHUNK_OVERLAP if overlap is None else overlap

        try:
            chunker = get_chunking_strategy(
                strategy_name=strategy,
                min_tokens=min_tok,
                max_tokens=max_tok,
                overlap=ovl,
            )
        except ValueError as exc:
            raise DocumentValidationError(str(exc)) from exc

        raw_chunks = chunker.chunk(content)
        if len(raw_chunks) > settings.MAX_CHUNKS_PER_DOCUMENT:
            raise DocumentTooLargeError(
                f"Document produced {len(raw_chunks)} chunks (max {settings.MAX_CHUNKS_PER_DOCUMENT})."
            )

        doc_id = f"doc-{uuid4().hex[:12]}"
        chunks = [
            ChunkItem(
                chunk_id=f"{doc_id}-chunk-{item['chunk_index']:04d}",
                document_id=doc_id,
                filename=clean_name,
                chunk_index=item["chunk_index"],
                heading=item["heading"],
                start_line=item["start_line"],
                end_line=item["end_line"],
                token_count=item["token_count"],
                chunking_strategy=item["chunking_strategy"],
                text=item["text"],
            )
            for item in raw_chunks
        ]

        metadata = DocumentMetadata(
            document_id=doc_id,
            filename=clean_name,
            file_size_bytes=len(raw_bytes),
            char_count=len(content),
            chunk_count=len(chunks),
            chunking_strategy=strategy,
            min_tokens=min_tok,
            max_tokens=max_tok,
            overlap=ovl,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        self._ensure_dirs()
        (self.documents_dir / f"{doc_id}.md").write_text(content, encoding="utf-8")
        record = {
            "document": metadata.model_dump(),
            "chunks": [c.model_dump() for c in chunks],
        }
        (self.metadata_dir / f"{doc_id}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        logger.info("Ingested document %s (%s) into %d chunks", doc_id, clean_name, len(chunks))
        return metadata, chunks

    def list_documents(self) -> list[DocumentMetadata]:
        """Return metadata for all stored documents, newest first."""
        if not self.metadata_dir.exists():
            return []

        docs: list[DocumentMetadata] = []
        for meta_file in self.metadata_dir.glob("*.json"):
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            docs.append(DocumentMetadata(**payload["document"]))

        docs.sort(key=lambda d: d.created_at, reverse=True)
        return docs

    def get_document_and_chunks(self, document_id: str) -> tuple[DocumentMetadata, list[ChunkItem]]:
        """Load metadata and chunks for a single document."""
        meta_path = self._meta_path(document_id)
        if not meta_path.exists():
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        doc = DocumentMetadata(**payload["document"])
        chunks = [ChunkItem(**c) for c in payload["chunks"]]
        return doc, chunks

    def get_document_text(self, document_id: str) -> tuple[DocumentMetadata, str]:
        """Load metadata and raw Markdown text for a single document."""
        doc, _ = self.get_document_and_chunks(document_id)
        doc_path = self._doc_path(document_id)
        if not doc_path.exists():
            raise DocumentNotFoundError(
                f"Raw Markdown file for document '{document_id}' not found."
            )
        return doc, doc_path.read_text(encoding="utf-8")

    def delete_document(self, document_id: str) -> None:
        """Delete a document's raw Markdown and metadata files."""
        meta_path = self._meta_path(document_id)
        doc_path = self._doc_path(document_id)

        if not meta_path.exists() and not doc_path.exists():
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")

        if meta_path.exists():
            meta_path.unlink()
        if doc_path.exists():
            doc_path.unlink()
        logger.info("Deleted document %s", document_id)

    def _meta_path(self, document_id: str) -> Path:
        safe_id = Path(document_id).name
        return self.metadata_dir / f"{safe_id}.json"

    def _doc_path(self, document_id: str) -> Path:
        safe_id = Path(document_id).name
        return self.documents_dir / f"{safe_id}.md"
