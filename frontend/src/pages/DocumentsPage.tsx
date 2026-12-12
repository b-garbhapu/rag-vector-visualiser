import { useState, type ChangeEvent, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { FileText, Trash2, Upload } from 'lucide-react';
import {
  deleteDocument,
  getDocumentChunks,
  listDocuments,
  uploadDocument,
} from '../services/api';
import type { ChunkingStrategy } from '../types/api';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DocumentsPage() {
  const queryClient = useQueryClient();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [strategy, setStrategy] = useState<ChunkingStrategy>('markdown_recursive');
  const [maxTokens, setMaxTokens] = useState<number>(800);
  const [overlap, setOverlap] = useState<number>(120);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  });

  const chunksQuery = useQuery({
    queryKey: ['document-chunks', selectedDocId],
    queryFn: () => getDocumentChunks(selectedDocId!),
    enabled: Boolean(selectedDocId),
  });

  const uploadMutation = useMutation({
    mutationFn: uploadDocument,
    onSuccess: (result) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] });
      setSelectedDocId(result.document.document_id);
      setSelectedFile(null);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: deleteDocument,
    onSuccess: (_res, deletedId) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] });
      if (selectedDocId === deletedId) {
        setSelectedDocId(null);
      }
    },
  });

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setSelectedFile(file);
  };

  const handleUpload = (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    uploadMutation.mutate({
      file: selectedFile,
      strategy,
      maxTokens,
      overlap,
    });
  };

  const documents = docsQuery.data?.documents ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
          Documents &amp; Chunking
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Upload Markdown files, compare chunking strategies, and inspect every chunk.
        </p>
      </div>

      <form
        onSubmit={handleUpload}
        className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 space-y-4"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-zinc-400 mb-1.5">
              Markdown file (.md)
            </label>
            <input
              type="file"
              accept=".md,text/markdown"
              onChange={handleFileChange}
              className="block w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-200 file:mr-3 file:rounded file:border-0 file:bg-zinc-800 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-zinc-200 hover:file:bg-zinc-700"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-zinc-400 mb-1.5">
              Chunking strategy
            </label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-200"
            >
              <option value="markdown_recursive">Markdown Recursive (default)</option>
              <option value="markdown_aware">Markdown Aware</option>
              <option value="fixed_size">Fixed Size</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Max tokens
              </label>
              <input
                type="number"
                min={50}
                max={2000}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-2 font-mono text-xs text-zinc-200"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Overlap
              </label>
              <input
                type="number"
                min={0}
                max={500}
                value={overlap}
                onChange={(e) => setOverlap(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-2 font-mono text-xs text-zinc-200"
              />
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between gap-4">
          <div className="text-xs">
            {uploadMutation.isError && (
              <span className="text-rose-400">{uploadMutation.error.message}</span>
            )}
            {uploadMutation.isSuccess && (
              <span className="text-emerald-400">
                Uploaded {uploadMutation.data.document.filename} (
                {uploadMutation.data.document.chunk_count} chunks)
              </span>
            )}
          </div>
          <button
            type="submit"
            disabled={!selectedFile || uploadMutation.isPending}
            className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            {uploadMutation.isPending ? 'Uploading...' : 'Upload & Chunk'}
          </button>
        </div>
      </form>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-5 rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
          <h2 className="text-sm font-medium text-zinc-200 mb-3">
            Ingested Documents ({documents.length})
          </h2>

          {docsQuery.isLoading ? (
            <div className="text-xs text-zinc-500">Loading documents...</div>
          ) : documents.length === 0 ? (
            <div className="rounded-md border border-dashed border-zinc-800 p-6 text-center text-xs text-zinc-500">
              No Markdown files uploaded yet.
            </div>
          ) : (
            <div className="space-y-2">
              {documents.map((doc) => {
                const isSelected = doc.document_id === selectedDocId;
                return (
                  <div
                    key={doc.document_id}
                    className={`flex items-center justify-between rounded-md border p-3 transition-colors ${
                      isSelected
                        ? 'border-indigo-500/60 bg-indigo-500/10'
                        : 'border-zinc-800 bg-zinc-950/50 hover:border-zinc-700'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setSelectedDocId(doc.document_id)}
                      className="flex flex-1 items-start gap-2.5 text-left"
                    >
                      <FileText className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
                      <div>
                        <div className="text-xs font-medium text-zinc-100">
                          {doc.filename}
                        </div>
                        <div className="mt-1 flex flex-wrap gap-2 font-mono text-[11px] text-zinc-400">
                          <span>{doc.chunk_count} chunks</span>
                          <span>{formatBytes(doc.file_size_bytes)}</span>
                          <span className="text-zinc-500">{doc.chunking_strategy}</span>
                        </div>
                      </div>
                    </button>
                    <button
                      type="button"
                      title="Delete document"
                      onClick={() => deleteMutation.mutate(doc.document_id)}
                      className="ml-2 rounded p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
          <h2 className="text-sm font-medium text-zinc-200 mb-3">
            Chunk Inspector
          </h2>

          {!selectedDocId ? (
            <div className="rounded-md border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
              Select a document on the left to inspect its chunks and metadata.
            </div>
          ) : chunksQuery.isLoading ? (
            <div className="text-xs text-zinc-500">Loading chunks...</div>
          ) : chunksQuery.isError ? (
            <div className="text-xs text-rose-400">{chunksQuery.error.message}</div>
          ) : (
            <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
              {chunksQuery.data?.chunks.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3.5 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-zinc-400">
                    <span className="text-indigo-400">
                      #{chunk.chunk_index} {chunk.heading ? `· ${chunk.heading}` : ''}
                    </span>
                    <span>
                      Lines {chunk.start_line}–{chunk.end_line} · ~{chunk.token_count} tokens
                    </span>
                  </div>
                  <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-zinc-200">
                    {chunk.text}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
