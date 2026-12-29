"""
Document ingestion, validation, chunking, and local persistence service.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.models.document import ChunkItem, ChunkSetMetadata, DocumentMetadata
from app.services.chunking_strategies import get_chunking_strategy, semantic_chunk_text
from app.services.document_parsers import DocumentParseError, extract_markdown

logger = logging.getLogger(__name__)


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails validation."""


class DocumentTooLargeError(ValueError):
    """Raised when an uploaded document exceeds size limits."""


class DocumentNotFoundError(FileNotFoundError):
    """Raised when a requested document_id does not exist."""


class DocumentService:
    """Handles Markdown upload validation, chunking, and local file/metadata storage."""

    def __init__(
        self,
        documents_dir: Path | None = None,
        metadata_dir: Path | None = None,
        chunk_sets_dir: Path | None = None,
    ):
        self.documents_dir = Path(documents_dir or settings.documents_dir).resolve()
        self.metadata_dir = Path(metadata_dir or settings.metadata_dir).resolve()
        self.chunk_sets_dir = Path(
            chunk_sets_dir or (Path(settings.storage_dir) / "chunk_sets")
        ).resolve()

    def _ensure_dirs(self) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_sets_dir.mkdir(parents=True, exist_ok=True)

    def ingest_markdown(
        self,
        filename: str,
        raw_bytes: bytes,
        strategy: str = "markdown_recursive",
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        overlap: int | None = None,
        chunk_set_label: str | None = None,
        precomputed_chunks: list[dict] | None = None,
    ) -> tuple[DocumentMetadata, list[ChunkItem]]:
        """Validate, chunk, and persist an uploaded document."""
        clean_name, ext, content = self.validate_and_parse(filename, raw_bytes)
        min_tok = settings.MIN_CHUNK_TOKENS if min_tokens is None else min_tokens
        max_tok = settings.MAX_CHUNK_TOKENS if max_tokens is None else max_tokens
        ovl = settings.CHUNK_OVERLAP if overlap is None else overlap

        if precomputed_chunks is not None:
            raw_chunks = precomputed_chunks
        else:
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

        return self._persist_document(
            clean_name=clean_name,
            file_size_bytes=len(raw_bytes),
            content=content,
            strategy=strategy,
            min_tok=min_tok,
            max_tok=max_tok,
            ovl=ovl,
            raw_chunks=raw_chunks,
            chunk_set_label=chunk_set_label,
        )

    def validate_and_parse(self, filename: str, raw_bytes: bytes) -> tuple[str, str, str]:
        """Validate file extension/size and parse bytes into normalized Markdown text."""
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
            content = extract_markdown(ext, raw_bytes)
        except DocumentParseError as exc:
            raise DocumentValidationError(str(exc)) from exc

        if not content.strip():
            raise DocumentValidationError(
                f"Uploaded .{ext} file contains no readable text."
            )

        if len(content) > settings.MAX_DOCUMENT_CHARS:
            raise DocumentTooLargeError(
                f"Document exceeds maximum length of {settings.MAX_DOCUMENT_CHARS:,} characters."
            )
        return clean_name, ext, content

    async def ingest_semantic(
        self,
        filename: str,
        raw_bytes: bytes,
        ollama,
        embedding_model: str,
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        overlap: int | None = None,
        chunk_set_label: str | None = None,
    ) -> tuple[DocumentMetadata, list[ChunkItem]]:
        """Validate, semantically chunk via Ollama embeddings, and persist an uploaded file."""
        clean_name, _, content = self.validate_and_parse(filename, raw_bytes)
        min_tok = settings.MIN_CHUNK_TOKENS if min_tokens is None else min_tokens
        max_tok = settings.MAX_CHUNK_TOKENS if max_tokens is None else max_tokens
        ovl = settings.CHUNK_OVERLAP if overlap is None else overlap

        try:
            raw_chunks = await semantic_chunk_text(
                markdown_content=content,
                ollama=ollama,
                embedding_model=embedding_model,
                min_tokens=min_tok,
                max_tokens=max_tok,
                overlap=ovl,
            )
        except ValueError as exc:
            raise DocumentValidationError(str(exc)) from exc

        return self._persist_document(
            clean_name=clean_name,
            file_size_bytes=len(raw_bytes),
            content=content,
            strategy="semantic",
            min_tok=min_tok,
            max_tok=max_tok,
            ovl=ovl,
            raw_chunks=raw_chunks,
            chunk_set_label=chunk_set_label,
        )

    def _persist_document(
        self,
        clean_name: str,
        file_size_bytes: int,
        content: str,
        strategy: str,
        min_tok: int,
        max_tok: int,
        ovl: int,
        raw_chunks: list[dict],
        chunk_set_label: str | None = None,
    ) -> tuple[DocumentMetadata, list[ChunkItem]]:
        """Persist parsed Markdown, metadata, and chunk records to disk."""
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
            file_size_bytes=file_size_bytes,
            char_count=len(content),
            chunk_count=len(chunks),
            chunking_strategy=strategy,
            min_tokens=min_tok,
            max_tokens=max_tok,
            overlap=ovl,
            chunk_set_label=chunk_set_label.strip() if chunk_set_label and chunk_set_label.strip() else None,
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
        # Clean up any extra chunk sets created for this document
        if self.chunk_sets_dir.exists():
            for cs_file in self.chunk_sets_dir.glob("*.json"):
                try:
                    payload = json.loads(cs_file.read_text(encoding="utf-8"))
                    if payload.get("chunk_set", {}).get("document_id") == document_id:
                        cs_file.unlink()
                except (OSError, ValueError):
                    continue
        logger.info("Deleted document %s", document_id)

    def _default_chunk_set_meta(self, doc: DocumentMetadata) -> ChunkSetMetadata:
        return ChunkSetMetadata(
            chunk_set_id=f"{doc.document_id}-cs-default",
            document_id=doc.document_id,
            filename=doc.filename,
            label=doc.chunk_set_label
            or f"{doc.chunking_strategy} · {doc.min_tokens}–{doc.max_tokens}t",
            chunking_strategy=doc.chunking_strategy,
            min_tokens=doc.min_tokens,
            max_tokens=doc.max_tokens,
            overlap=doc.overlap,
            chunk_count=doc.chunk_count,
            created_at=doc.created_at,
            is_default=True,
        )

    def list_chunk_sets(self, document_id: str | None = None) -> list[ChunkSetMetadata]:
        """List all chunk sets (default from upload + any extra runs), optionally filtered by document_id."""
        sets: list[ChunkSetMetadata] = []
        if document_id is not None:
            doc, _ = self.get_document_and_chunks(document_id)
            sets.append(self._default_chunk_set_meta(doc))
        else:
            for doc in self.list_documents():
                sets.append(self._default_chunk_set_meta(doc))

        if self.chunk_sets_dir.exists():
            for cs_file in self.chunk_sets_dir.glob("*.json"):
                payload = json.loads(cs_file.read_text(encoding="utf-8"))
                cs_meta = ChunkSetMetadata(**payload["chunk_set"])
                if document_id is None or cs_meta.document_id == document_id:
                    sets.append(cs_meta)

        sets.sort(key=lambda s: (s.filename.lower(), s.created_at))
        return sets

    def get_chunk_set(self, chunk_set_id: str) -> tuple[ChunkSetMetadata, list[ChunkItem]]:
        """Load metadata and chunks for either a default or extra chunk set."""
        if chunk_set_id.endswith("-cs-default"):
            doc_id = chunk_set_id[: -len("-cs-default")]
            doc, chunks = self.get_document_and_chunks(doc_id)
            return self._default_chunk_set_meta(doc), chunks

        cs_path = self.chunk_sets_dir / f"{Path(chunk_set_id).name}.json"
        if not cs_path.exists():
            raise DocumentNotFoundError(f"Chunk set '{chunk_set_id}' not found.")
        payload = json.loads(cs_path.read_text(encoding="utf-8"))
        cs_meta = ChunkSetMetadata(**payload["chunk_set"])
        chunks = [ChunkItem(**c) for c in payload["chunks"]]
        return cs_meta, chunks

    async def create_chunk_set(
        self,
        document_id: str,
        strategy: str = "markdown_recursive",
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        overlap: int | None = None,
        label: str | None = None,
        ollama=None,
        embedding_model: str | None = None,
    ) -> tuple[ChunkSetMetadata, list[ChunkItem]]:
        """Generate and persist a new chunk set for an already-uploaded document."""
        doc, content = self.get_document_text(document_id)
        min_tok = settings.MIN_CHUNK_TOKENS if min_tokens is None else min_tokens
        max_tok = settings.MAX_CHUNK_TOKENS if max_tokens is None else max_tokens
        ovl = settings.CHUNK_OVERLAP if overlap is None else overlap

        if strategy == "semantic":
            if ollama is None or not embedding_model:
                raise DocumentValidationError(
                    "Semantic chunking requires an Ollama embedding model."
                )
            try:
                raw_chunks = await semantic_chunk_text(
                    markdown_content=content,
                    ollama=ollama,
                    embedding_model=embedding_model,
                    min_tokens=min_tok,
                    max_tokens=max_tok,
                    overlap=ovl,
                )
            except ValueError as exc:
                raise DocumentValidationError(str(exc)) from exc
        else:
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

        cs_id = f"cs-{uuid4().hex[:10]}"
        chunks = [
            ChunkItem(
                chunk_id=f"{cs_id}-chunk-{item['chunk_index']:04d}",
                document_id=doc.document_id,
                filename=doc.filename,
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

        resolved_label = (
            label.strip()
            if label and label.strip()
            else f"{strategy} · {min_tok}–{max_tok}t"
        )
        cs_meta = ChunkSetMetadata(
            chunk_set_id=cs_id,
            document_id=doc.document_id,
            filename=doc.filename,
            label=resolved_label,
            chunking_strategy=strategy,
            min_tokens=min_tok,
            max_tokens=max_tok,
            overlap=ovl,
            chunk_count=len(chunks),
            created_at=datetime.now(timezone.utc).isoformat(),
            is_default=False,
        )

        self._ensure_dirs()
        (self.chunk_sets_dir / f"{cs_id}.json").write_text(
            json.dumps(
                {
                    "chunk_set": cs_meta.model_dump(),
                    "chunks": [c.model_dump() for c in chunks],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(
            "Created chunk set %s (%s, %d chunks) for %s",
            cs_id,
            strategy,
            len(chunks),
            doc.filename,
        )
        return cs_meta, chunks

    def delete_chunk_set(self, document_id: str, chunk_set_id: str) -> None:
        """Delete an extra chunk set belonging to document_id."""
        if chunk_set_id.endswith("-cs-default"):
            raise DocumentValidationError(
                "The default chunk set cannot be deleted separately; delete the document instead."
            )
        cs_path = self.chunk_sets_dir / f"{Path(chunk_set_id).name}.json"
        if not cs_path.exists():
            raise DocumentNotFoundError(f"Chunk set '{chunk_set_id}' not found.")
        payload = json.loads(cs_path.read_text(encoding="utf-8"))
        if payload.get("chunk_set", {}).get("document_id") != document_id:
            raise DocumentNotFoundError(
                f"Chunk set '{chunk_set_id}' not found for document '{document_id}'."
            )
        cs_path.unlink()
        logger.info("Deleted chunk set %s for document %s", chunk_set_id, document_id)

    def _meta_path(self, document_id: str) -> Path:
        safe_id = Path(document_id).name
        return self.metadata_dir / f"{safe_id}.json"

    def _doc_path(self, document_id: str) -> Path:
        safe_id = Path(document_id).name
        return self.documents_dir / f"{safe_id}.md"
