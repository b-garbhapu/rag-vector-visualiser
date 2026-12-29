import { useMemo, useState, type ChangeEvent, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { FileText, Plus, Trash2, Upload, X } from 'lucide-react';
import {
  createChunkSet,
  deleteChunkSet,
  deleteDocument,
  getChunkSetDetail,
  listDocumentChunkSets,
  listDocuments,
  listEmbeddingModels,
  uploadDocument,
} from '../services/api';
import { partitionOllamaModels } from '../utils/models';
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
  const [semanticModel, setSemanticModel] = useState<string>('');
  const [minTokens, setMinTokens] = useState<number>(100);
  const [maxTokens, setMaxTokens] = useState<number>(800);
  const [overlap, setOverlap] = useState<number>(120);
  const [uploadChunkSetLabel, setUploadChunkSetLabel] = useState<string>('');
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [selectedChunkSetId, setSelectedChunkSetId] = useState<string | null>(
    null,
  );
  const [showNewChunkSet, setShowNewChunkSet] = useState(false);
  const [csStrategy, setCsStrategy] =
    useState<ChunkingStrategy>('sentence_window');
  const [csMinTokens, setCsMinTokens] = useState<number>(100);
  const [csMaxTokens, setCsMaxTokens] = useState<number>(500);
  const [csOverlap, setCsOverlap] = useState<number>(80);
  const [csLabel, setCsLabel] = useState<string>('');

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  });

  const chunkSetsQuery = useQuery({
    queryKey: ['chunk-sets', selectedDocId],
    queryFn: () => listDocumentChunkSets(selectedDocId!),
    enabled: Boolean(selectedDocId),
  });

  const activeChunkSetId =
    selectedChunkSetId &&
    chunkSetsQuery.data?.chunk_sets.some(
      (s) => s.chunk_set_id === selectedChunkSetId,
    )
      ? selectedChunkSetId
      : (chunkSetsQuery.data?.chunk_sets[0]?.chunk_set_id ?? null);

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
    enabled:
      strategy === 'semantic' ||
      (showNewChunkSet && csStrategy === 'semantic'),
  });

  const { embeddingModels, unclassifiedModels } = useMemo(
    () => partitionOllamaModels(modelsQuery.data?.models ?? []),
    [modelsQuery.data?.models],
  );
  const semanticCandidates = useMemo(
    () => [...embeddingModels, ...unclassifiedModels],
    [embeddingModels, unclassifiedModels],
  );
  const activeSemanticModel = semanticModel || semanticCandidates[0]?.name || '';

  const chunksQuery = useQuery({
    queryKey: ['chunk-set-detail', activeChunkSetId],
    queryFn: () => getChunkSetDetail(activeChunkSetId!),
    enabled: Boolean(activeChunkSetId),
  });

  const uploadMutation = useMutation({
    mutationFn: uploadDocument,
    onSuccess: (result) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] });
      void queryClient.invalidateQueries({ queryKey: ['all-chunk-sets'] });
      setSelectedDocId(result.document.document_id);
      setSelectedFile(null);
      setUploadChunkSetLabel('');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: deleteDocument,
    onSuccess: (_res, deletedId) => {
      void queryClient.invalidateQueries({ queryKey: ['documents'] });
      void queryClient.invalidateQueries({ queryKey: ['chunk-sets'] });
      if (selectedDocId === deletedId) {
        setSelectedDocId(null);
        setSelectedChunkSetId(null);
      }
    },
  });

  const createChunkSetMutation = useMutation({
    mutationFn: createChunkSet,
    onSuccess: (created) => {
      void queryClient.invalidateQueries({
        queryKey: ['chunk-sets', selectedDocId],
      });
      void queryClient.invalidateQueries({ queryKey: ['all-chunk-sets'] });
      setSelectedChunkSetId(created.chunk_set.chunk_set_id);
      setCsLabel('');
      setShowNewChunkSet(false);
    },
  });

  const deleteChunkSetMutation = useMutation({
    mutationFn: (params: { documentId: string; chunkSetId: string }) =>
      deleteChunkSet(params.documentId, params.chunkSetId),
    onSuccess: (_res, vars) => {
      void queryClient.invalidateQueries({
        queryKey: ['chunk-sets', vars.documentId],
      });
      void queryClient.invalidateQueries({ queryKey: ['all-chunk-sets'] });
      if (selectedChunkSetId === vars.chunkSetId) {
        setSelectedChunkSetId(null);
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
      minTokens,
      maxTokens,
      overlap,
      embeddingModel:
        strategy === 'semantic' && activeSemanticModel
          ? activeSemanticModel
          : undefined,
      chunkSetLabel: uploadChunkSetLabel.trim() || undefined,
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
          Upload Markdown, text, HTML, Word, or PDF files, compare chunking strategies, and inspect every chunk.
        </p>
      </div>

      <form
        onSubmit={handleUpload}
        className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 space-y-4"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-zinc-400 mb-1.5">
              Document (.md, .txt, .html, .docx, .pdf)
            </label>
            <input
              type="file"
              accept=".md,.txt,.html,.htm,.docx,.pdf,text/markdown,text/plain,text/html,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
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
              <option value="sentence_window">Sentence Window</option>
              <option value="contextual_headers">Contextual Headers</option>
              <option value="parent_child">Parent–Child (Hierarchical)</option>
              <option value="semantic">Semantic (Ollama embeddings)</option>
            </select>
          </div>

          {strategy === 'semantic' && (
            <div className="md:col-span-4 rounded-md border border-indigo-500/30 bg-indigo-500/5 px-3 py-2.5 flex flex-wrap items-center justify-between gap-3">
              <div className="text-[11px] text-zinc-300">
                <strong className="font-medium text-indigo-300">Semantic chunking:</strong>{' '}
                Embeds sentences locally via Ollama and splits wherever cosine similarity drops sharply (topic shifts).
              </div>
              <select
                value={activeSemanticModel}
                onChange={(e) => setSemanticModel(e.target.value)}
                disabled={semanticCandidates.length === 0}
                aria-label="Semantic chunking embedding model"
                className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-200 disabled:opacity-50"
              >
                {semanticCandidates.length === 0 ? (
                  <option value="">No embedding models</option>
                ) : (
                  semanticCandidates.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name}
                    </option>
                  ))
                )}
              </select>
            </div>
          )}

          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Min tokens
              </label>
              <input
                type="number"
                min={20}
                max={2000}
                value={minTokens}
                onChange={(e) => setMinTokens(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-2 font-mono text-xs text-zinc-200"
              />
            </div>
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
          <div className="md:col-span-4">
            <label className="block text-xs font-medium text-zinc-400 mb-1.5">
              Chunk set label (optional)
            </label>
            <input
              type="text"
              value={uploadChunkSetLabel}
              onChange={(e) => setUploadChunkSetLabel(e.target.value)}
              placeholder="e.g. hp-recursive-800t (auto-generated from strategy & tokens if blank)"
              className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-600"
            />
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
                      onClick={() => {
                        setSelectedDocId(doc.document_id);
                        setSelectedChunkSetId(null);
                        setShowNewChunkSet(false);
                      }}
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

        <div className="lg:col-span-7 rounded-lg border border-zinc-800 bg-zinc-900/40 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-medium text-zinc-200">
              Chunk Sets &amp; Inspector
            </h2>
            {selectedDocId && (
              <button
                type="button"
                onClick={() => setShowNewChunkSet((prev) => !prev)}
                className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1 text-[11px] font-medium text-indigo-300 hover:bg-indigo-500/20"
              >
                {showNewChunkSet ? (
                  <>
                    <X className="h-3 w-3" />
                    Cancel
                  </>
                ) : (
                  <>
                    <Plus className="h-3 w-3" />
                    New Chunk Set
                  </>
                )}
              </button>
            )}
          </div>

          {!selectedDocId ? (
            <div className="rounded-md border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
              Select a document on the left to inspect or create chunk sets with different strategies.
            </div>
          ) : (
            <>
              {showNewChunkSet && (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (!selectedDocId) return;
                    createChunkSetMutation.mutate({
                      documentId: selectedDocId,
                      strategy: csStrategy,
                      minTokens: csMinTokens,
                      maxTokens: csMaxTokens,
                      overlap: csOverlap,
                      label: csLabel.trim() || undefined,
                      embeddingModel:
                        csStrategy === 'semantic' && activeSemanticModel
                          ? activeSemanticModel
                          : undefined,
                    });
                  }}
                  className="rounded-md border border-indigo-500/30 bg-indigo-950/15 p-3 space-y-2.5"
                >
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <select
                      value={csStrategy}
                      onChange={(e) =>
                        setCsStrategy(e.target.value as ChunkingStrategy)
                      }
                      className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
                    >
                      <option value="markdown_recursive">Markdown Recursive</option>
                      <option value="markdown_aware">Markdown Aware</option>
                      <option value="fixed_size">Fixed Size</option>
                      <option value="sentence_window">Sentence Window</option>
                      <option value="contextual_headers">Contextual Headers</option>
                      <option value="parent_child">Parent–Child</option>
                      <option value="semantic">Semantic (Ollama embeddings)</option>
                    </select>
                    <input
                      type="text"
                      value={csLabel}
                      onChange={(e) => setCsLabel(e.target.value)}
                      placeholder="Label (optional)"
                      className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-600"
                    />
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <input
                      type="number"
                      min={20}
                      max={2000}
                      value={csMinTokens}
                      onChange={(e) => setCsMinTokens(Number(e.target.value))}
                      aria-label="Chunk set min tokens"
                      placeholder="Min"
                      className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-200"
                    />
                    <input
                      type="number"
                      min={50}
                      max={2000}
                      value={csMaxTokens}
                      onChange={(e) => setCsMaxTokens(Number(e.target.value))}
                      aria-label="Chunk set max tokens"
                      placeholder="Max"
                      className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-200"
                    />
                    <input
                      type="number"
                      min={0}
                      max={500}
                      value={csOverlap}
                      onChange={(e) => setCsOverlap(Number(e.target.value))}
                      aria-label="Chunk set overlap"
                      placeholder="Overlap"
                      className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-200"
                    />
                  </div>
                  {csStrategy === 'semantic' && (
                    <select
                      value={activeSemanticModel}
                      onChange={(e) => setSemanticModel(e.target.value)}
                      disabled={semanticCandidates.length === 0}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-200 disabled:opacity-50"
                    >
                      {semanticCandidates.length === 0 ? (
                        <option value="">No embedding models</option>
                      ) : (
                        semanticCandidates.map((m) => (
                          <option key={m.name} value={m.name}>
                            {m.name}
                          </option>
                        ))
                      )}
                    </select>
                  )}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-rose-400">
                      {createChunkSetMutation.isError
                        ? createChunkSetMutation.error.message
                        : ''}
                    </span>
                    <button
                      type="submit"
                      disabled={createChunkSetMutation.isPending}
                      className="rounded bg-indigo-600 px-3 py-1 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                    >
                      {createChunkSetMutation.isPending
                        ? 'Chunking...'
                        : 'Create Chunk Set'}
                    </button>
                  </div>
                </form>
              )}

              <div className="flex flex-wrap gap-1.5">
                {(chunkSetsQuery.data?.chunk_sets ?? []).map((cs) => {
                  const isActive = cs.chunk_set_id === activeChunkSetId;
                  return (
                    <div
                      key={cs.chunk_set_id}
                      className={`inline-flex items-start gap-2 rounded-md border px-2.5 py-1.5 text-[11px] transition-colors ${
                        isActive
                          ? 'border-indigo-500/70 bg-indigo-500/15 text-indigo-100'
                          : 'border-zinc-800 bg-zinc-950/70 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedChunkSetId(cs.chunk_set_id)}
                        className="text-left font-mono"
                      >
                        <div className="font-medium text-zinc-100">
                          {cs.label}
                        </div>
                        <div className="mt-0.5 text-[10px] text-zinc-400">
                          {cs.document_id.slice(0, 10)} · {cs.chunking_strategy}{' '}
                          · {cs.min_tokens}–{cs.max_tokens}t · ovl {cs.overlap} ·{' '}
                          {cs.chunk_count} chunks
                        </div>
                      </button>
                      {!cs.is_default && (
                        <button
                          type="button"
                          title="Delete chunk set"
                          onClick={() =>
                            deleteChunkSetMutation.mutate({
                              documentId: cs.document_id,
                              chunkSetId: cs.chunk_set_id,
                            })
                          }
                          className="ml-0.5 mt-0.5 rounded p-0.5 text-zinc-500 hover:text-rose-400"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>

              {chunksQuery.isLoading ? (
                <div className="text-xs text-zinc-500">Loading chunks...</div>
              ) : chunksQuery.isError ? (
                <div className="text-xs text-rose-400">
                  {chunksQuery.error.message}
                </div>
              ) : (
                <div className="space-y-3 max-h-[500px] overflow-y-auto pr-1">
                  {chunksQuery.data?.chunks.map((chunk) => (
                    <div
                      key={chunk.chunk_id}
                      className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3.5 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-zinc-400">
                        <span className="text-indigo-400">
                          #{chunk.chunk_index}{' '}
                          {chunk.heading ? `· ${chunk.heading}` : ''}
                        </span>
                        <span>
                          Lines {chunk.start_line}–{chunk.end_line} · ~
                          {chunk.token_count} tokens
                        </span>
                      </div>
                      <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-zinc-200">
                        {chunk.text}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
