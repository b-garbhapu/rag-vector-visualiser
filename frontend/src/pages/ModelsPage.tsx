import { Fragment, useMemo, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Pencil,
  Play,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react';
import {
  deleteCollection,
  deleteDocumentFromCollection,
  generateEmbeddings,
  listAllChunkSets,
  listCollections,
  listDocuments,
  listEmbeddingModels,
  renameCollection,
} from '../services/api';
import { partitionOllamaModels } from '../utils/models';

function formatBytes(bytes: number | null): string {
  if (!bytes) return '—';
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  return `${mb.toFixed(0)} MB`;
}

export function ModelsPage() {
  const queryClient = useQueryClient();
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [modelFilter, setModelFilter] = useState<'all' | 'embedding' | 'llm'>(
    'all',
  );
  const [collectionName, setCollectionName] = useState<string>('');
  const [targetCollection, setTargetCollection] = useState<string>('');
  const [collectionMode, setCollectionMode] = useState<'new' | 'existing'>(
    'new',
  );
  const [selectedBackend, setSelectedBackend] = useState<
    'numpy' | 'chroma' | 'qdrant'
  >('numpy');
  const [selectedChunkSetIds, setSelectedChunkSetIds] = useState<string[]>([]);
  const [expandedCollections, setExpandedCollections] = useState<string[]>([]);
  const [renamingCollection, setRenamingCollection] = useState<string | null>(
    null,
  );
  const [renameValue, setRenameValue] = useState<string>('');
  const [checkedDocsByCollection, setCheckedDocsByCollection] = useState<
    Record<string, string[]>
  >({});

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
  });

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  });

  const chunkSetsQuery = useQuery({
    queryKey: ['all-chunk-sets'],
    queryFn: listAllChunkSets,
  });

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const embedMutation = useMutation({
    mutationFn: generateEmbeddings,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      void queryClient.invalidateQueries({ queryKey: ['projection'] });
    },
  });

  const deleteColMutation = useMutation({
    mutationFn: deleteCollection,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      void queryClient.invalidateQueries({ queryKey: ['projection'] });
    },
  });

  const renameColMutation = useMutation({
    mutationFn: (params: { oldName: string; newName: string }) =>
      renameCollection(params.oldName, params.newName),
    onSuccess: () => {
      setRenamingCollection(null);
      setRenameValue('');
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      void queryClient.invalidateQueries({ queryKey: ['projection'] });
    },
  });

  const deleteColDocMutation = useMutation({
    mutationFn: (params: { collectionName: string; documentId: string }) =>
      deleteDocumentFromCollection(params.collectionName, params.documentId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      void queryClient.invalidateQueries({ queryKey: ['projection'] });
    },
  });

  const batchDeleteDocsMutation = useMutation({
    mutationFn: async (params: {
      collectionName: string;
      documentIds: string[];
    }) => {
      for (const docId of params.documentIds) {
        await deleteDocumentFromCollection(params.collectionName, docId);
      }
    },
    onSuccess: (_data, vars) => {
      setCheckedDocsByCollection((prev) => ({
        ...prev,
        [vars.collectionName]: [],
      }));
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      void queryClient.invalidateQueries({ queryKey: ['projection'] });
    },
  });

  const models = useMemo(
    () => modelsQuery.data?.models ?? [],
    [modelsQuery.data?.models],
  );
  const { embeddingModels, completionModels, unclassifiedModels } = useMemo(
    () => partitionOllamaModels(models),
    [models],
  );
  const filteredModels = useMemo(() => {
    if (modelFilter === 'embedding') return embeddingModels;
    if (modelFilter === 'llm') return completionModels;
    return models;
  }, [modelFilter, models, embeddingModels, completionModels]);
  const selectableEmbeddingModels = useMemo(
    () => [...embeddingModels, ...unclassifiedModels],
    [embeddingModels, unclassifiedModels],
  );
  const documents = useMemo(
    () => docsQuery.data?.documents ?? [],
    [docsQuery.data?.documents],
  );
  const docMetaById = useMemo(() => {
    const map: Record<string, (typeof documents)[number]> = {};
    for (const doc of documents) {
      map[doc.document_id] = doc;
    }
    return map;
  }, [documents]);
  const collections = useMemo(
    () => collectionsQuery.data?.collections ?? [],
    [collectionsQuery.data?.collections],
  );

  const activeModel =
    selectedModel || selectableEmbeddingModels[0]?.name || '';

  const compatibleExistingCollections = useMemo(
    () =>
      collections.filter(
        (c) =>
          !c.collection_name.startsWith('exp_') &&
          (!activeModel || c.embedding_model === activeModel),
      ),
    [collections, activeModel],
  );
  const resolvedExistingCollection = compatibleExistingCollections.some(
    (c) => c.collection_name === targetCollection,
  )
    ? targetCollection
    : (compatibleExistingCollections[0]?.collection_name ?? '');
  const resolvedCollectionName =
    collectionMode === 'new'
      ? collectionName.trim()
      : resolvedExistingCollection;

  const chunkSets = useMemo(
    () => chunkSetsQuery.data?.chunk_sets ?? [],
    [chunkSetsQuery.data?.chunk_sets],
  );

  const toggleChunkSet = (csId: string) => {
    setSelectedChunkSetIds((prev) =>
      prev.includes(csId) ? prev.filter((id) => id !== csId) : [...prev, csId],
    );
  };

  const toggleCollectionExpanded = (name: string) => {
    setExpandedCollections((prev) =>
      prev.includes(name) ? prev.filter((n) => n !== name) : [...prev, name],
    );
  };

  const toggleCollectionDocChecked = (colName: string, docId: string) => {
    setCheckedDocsByCollection((prev) => {
      const current = prev[colName] ?? [];
      const next = current.includes(docId)
        ? current.filter((id) => id !== docId)
        : [...current, docId];
      return { ...prev, [colName]: next };
    });
  };

  const handleGenerate = (e: FormEvent) => {
    e.preventDefault();
    if (!activeModel || !resolvedCollectionName || selectedChunkSetIds.length === 0)
      return;
    const existingCol = compatibleExistingCollections.find(
      (c) => c.collection_name === resolvedExistingCollection,
    );
    embedMutation.mutate({
      model: activeModel,
      chunkSetIds: selectedChunkSetIds,
      collectionName: resolvedCollectionName,
      createNewCollection: false,
      vectorBackend:
        collectionMode === 'new'
          ? selectedBackend
          : existingCol?.vector_backend,
    });
  };

  return (
    <div className="space-y-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
            Models &amp; Embeddings
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Discover local Ollama models, generate chunk embeddings, and manage vector collections.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            void modelsQuery.refetch();
            void collectionsQuery.refetch();
          }}
          className="inline-flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh models
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-5 rounded-lg border border-zinc-800 bg-zinc-900/40 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-medium text-zinc-200">
              <Cpu className="h-4 w-4 text-indigo-400" />
              Available Ollama Models ({models.length})
            </h2>
            <span
              className={`font-mono text-[11px] ${
                modelsQuery.data?.connected ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {modelsQuery.data?.connected ? 'connected' : 'offline'}
            </span>
          </div>

          {modelsQuery.isLoading ? (
            <div className="text-xs text-zinc-500">Querying Ollama...</div>
          ) : !modelsQuery.data?.connected ? (
            <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3 text-xs text-zinc-400">
              Could not reach Ollama ({modelsQuery.data?.error ?? 'offline'}). Start Ollama locally and click Refresh models.
            </div>
          ) : models.length === 0 ? (
            <div className="rounded-md border border-dashed border-zinc-800 p-4 text-xs text-zinc-500">
              No local models found. Pull an embedding model (e.g. via <code className="text-zinc-300">ollama pull</code>) and refresh.
            </div>
          ) : (
            <>
              <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-0.5 text-[11px]">
                {(
                  [
                    { id: 'all', label: `All (${models.length})` },
                    {
                      id: 'embedding',
                      label: `Embedding (${embeddingModels.length})`,
                    },
                    { id: 'llm', label: `LLM (${completionModels.length})` },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setModelFilter(tab.id)}
                    className={`rounded px-2.5 py-1 transition-colors ${
                      modelFilter === tab.id
                        ? 'bg-indigo-600 text-white'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {filteredModels.length === 0 ? (
                <div className="rounded-md border border-dashed border-zinc-800 p-4 text-xs text-zinc-500">
                  No {modelFilter === 'embedding' ? 'embedding' : 'LLM'} models detected.
                </div>
              ) : (
                <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
                  {filteredModels.map((m) => {
                const isSelected = m.name === activeModel;
                const canEmbed =
                  m.supports_embedding || m.capabilities.length === 0;
                return (
                  <button
                    key={m.name}
                    type="button"
                    onClick={() => {
                      if (canEmbed) setSelectedModel(m.name);
                    }}
                    title={
                      canEmbed
                        ? 'Select for embedding generation'
                        : 'Text generation (LLM) model — not used for embeddings'
                    }
                    className={`w-full rounded-md border p-3 text-left transition-colors ${
                      isSelected
                        ? 'border-indigo-500/60 bg-indigo-500/10'
                        : canEmbed
                          ? 'border-zinc-800 bg-zinc-950/50 hover:border-zinc-700'
                          : 'cursor-default border-zinc-800/70 bg-zinc-950/30 opacity-80'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-medium text-zinc-100">
                        {m.name}
                      </span>
                      <div className="flex shrink-0 items-center gap-1">
                        {m.supports_embedding && (
                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                            embedding
                          </span>
                        )}
                        {m.supports_completion && (
                          <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">
                            llm
                          </span>
                        )}
                        {m.capabilities.length === 0 && (
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                            unclassified
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="mt-1 flex flex-wrap gap-3 font-mono text-[11px] text-zinc-400">
                      <span>{m.family ?? 'unknown family'}</span>
                      <span>{m.parameter_size ?? '—'}</span>
                      <span>{formatBytes(m.size_bytes)}</span>
                    </div>
                  </button>
                );
              })}
                </div>
              )}
            </>
          )}
        </div>

        <form
          onSubmit={handleGenerate}
          className="lg:col-span-7 rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-medium text-zinc-200">
              Generate Chunk Embeddings
            </h2>

            <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setCollectionMode('new')}
                className={`rounded px-2.5 py-1 transition-colors ${
                  collectionMode === 'new'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Create new collection
              </button>
              <button
                type="button"
                onClick={() => setCollectionMode('existing')}
                className={`rounded px-2.5 py-1 transition-colors ${
                  collectionMode === 'existing'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Add to existing
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              {collectionMode === 'new' ? (
                <>
                  <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                    Collection name <span className="text-rose-400">*</span>
                  </label>
                  <input
                    type="text"
                    required
                    value={collectionName}
                    onChange={(e) => setCollectionName(e.target.value)}
                    placeholder="e.g. docs_recursive_v1"
                    className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none"
                  />
                </>
              ) : (
                <>
                  <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                    Existing collection ({activeModel || 'select model'})
                  </label>
                  <select
                    value={resolvedExistingCollection}
                    onChange={(e) => setTargetCollection(e.target.value)}
                    disabled={compatibleExistingCollections.length === 0}
                    className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200 disabled:opacity-50"
                  >
                    {compatibleExistingCollections.length === 0 ? (
                      <option value="">
                        No compatible collections for this model
                      </option>
                    ) : (
                      compatibleExistingCollections.map((c) => (
                        <option
                          key={`${c.vector_backend}:${c.collection_name}`}
                          value={c.collection_name}
                        >
                          {c.collection_name} [{c.vector_backend}] ({c.vector_count} vec)
                        </option>
                      ))
                    )}
                  </select>
                </>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Embedding model
              </label>
              <select
                value={activeModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={selectableEmbeddingModels.length === 0}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200 disabled:opacity-50"
              >
                {selectableEmbeddingModels.length === 0 ? (
                  <option value="">No embedding models available</option>
                ) : (
                  <>
                    {embeddingModels.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name}
                      </option>
                    ))}
                    {unclassifiedModels.length > 0 && (
                      <optgroup label="Unclassified (no capabilities reported)">
                        {unclassifiedModels.map((m) => (
                          <option key={m.name} value={m.name}>
                            {m.name}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </>
                )}
              </select>
            </div>
          </div>

          {collectionMode === 'new' && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-zinc-800/80 bg-zinc-950/50 px-3 py-2">
              <span className="text-xs text-zinc-400">
                Vector store backend
              </span>
              <div className="inline-flex rounded border border-zinc-800 bg-zinc-950 p-0.5 text-[11px]">
                {(
                  [
                    { id: 'numpy', label: 'Local NumPy (exact)' },
                    { id: 'chroma', label: 'ChromaDB (HNSW)' },
                    { id: 'qdrant', label: 'Qdrant Local (exact)' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setSelectedBackend(opt.id)}
                    className={`rounded px-2.5 py-1 transition-colors ${
                      selectedBackend === opt.id
                        ? opt.id === 'chroma'
                          ? 'bg-amber-500/20 text-amber-200'
                          : opt.id === 'qdrant'
                            ? 'bg-rose-500/20 text-rose-200'
                            : 'bg-sky-500/20 text-sky-200'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-medium text-zinc-400">
                Chunk sets to embed ({selectedChunkSetIds.length} selected){' '}
                <span className="text-rose-400">*</span>
              </label>
              {selectedChunkSetIds.length > 0 && (
                <button
                  type="button"
                  onClick={() => setSelectedChunkSetIds([])}
                  className="text-[11px] text-indigo-400 hover:underline"
                >
                  Clear selection
                </button>
              )}
            </div>

            {chunkSets.length === 0 ? (
              <div className="rounded-md border border-dashed border-zinc-800 p-3 text-xs text-zinc-500">
                No chunk sets available yet. Upload a document in the Documents tab first.
              </div>
            ) : (
              <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                {chunkSets.map((cs) => {
                  const checked = selectedChunkSetIds.includes(cs.chunk_set_id);
                  return (
                    <button
                      key={cs.chunk_set_id}
                      type="button"
                      onClick={() => toggleChunkSet(cs.chunk_set_id)}
                      className={`w-full rounded-md border px-2.5 py-2 text-left text-xs transition-colors ${
                        checked
                          ? 'border-indigo-500 bg-indigo-500/15 text-indigo-100'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="min-w-0 truncate font-medium text-zinc-100">
                          {cs.filename}
                        </span>
                        <span className="shrink-0 rounded border border-zinc-700/80 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">
                          {cs.label}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-[10px] text-zinc-400">
                        {cs.document_id.slice(0, 10)} · {cs.chunking_strategy} ·{' '}
                        {cs.min_tokens}–{cs.max_tokens}t · ovl {cs.overlap} ·{' '}
                        {cs.chunk_count} chunks
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex items-center justify-between gap-4 pt-1">
            <div className="text-xs">
              {embedMutation.isError && (
                <span className="text-rose-400">{embedMutation.error.message}</span>
              )}
              {embedMutation.isSuccess && (
                <span className="text-emerald-400">
                  Embedded {embedMutation.data.embedded_chunks} chunks into{' '}
                  <code className="font-mono">
                    {embedMutation.data.collection.collection_name}
                  </code>{' '}
                  ({embedMutation.data.collection.dimensions} dims)
                </span>
              )}
            </div>
            <button
              type="submit"
              disabled={
                !activeModel ||
                !resolvedCollectionName ||
                selectedChunkSetIds.length === 0 ||
                embedMutation.isPending
              }
              className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {embedMutation.isPending ? 'Generating...' : 'Generate Embeddings'}
            </button>
          </div>
        </form>
      </div>

      <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-medium text-zinc-200">
          <Database className="h-4 w-4 text-emerald-400" />
          Vector Collections ({collections.length})
        </h2>
        <p className="text-xs text-zinc-400">
          Each collection stores vectors from a single compatible embedding model. Mixing incompatible models is blocked automatically.
        </p>

        {renameColMutation.isError && (
          <div className="rounded border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-300">
            {renameColMutation.error.message}
          </div>
        )}

        {collections.length === 0 ? (
          <div className="rounded-md border border-dashed border-zinc-800 p-6 text-center text-xs text-zinc-500">
            No vector collections yet. Generate embeddings above to create one.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 text-zinc-400">
                <tr>
                  <th className="py-2 pr-4 font-medium">Collection</th>
                  <th className="py-2 pr-4 font-medium">Backend</th>
                  <th className="py-2 pr-4 font-medium">Embedding Model</th>
                  <th className="py-2 pr-4 font-medium">Dimensions</th>
                  <th className="py-2 pr-4 font-medium">Vectors</th>
                  <th className="py-2 pr-4 font-medium">Docs</th>
                  <th className="py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60 font-mono">
                {collections.map((col) => {
                  const isExpanded = expandedCollections.includes(
                    col.collection_name,
                  );
                  const isExperimentCol =
                    col.collection_name.startsWith('exp_');
                  const isRenaming =
                    renamingCollection === col.collection_name;
                  const checkedDocs =
                    checkedDocsByCollection[col.collection_name] ?? [];
                  return (
                    <Fragment key={`${col.vector_backend}:${col.collection_name}`}>
                      <tr className="text-zinc-200">
                        <td className="py-2.5 pr-4">
                          {isRenaming ? (
                            <form
                              onSubmit={(e) => {
                                e.preventDefault();
                                if (!renameValue.trim()) return;
                                renameColMutation.mutate({
                                  oldName: col.collection_name,
                                  newName: renameValue.trim(),
                                });
                              }}
                              className="flex items-center gap-1.5"
                            >
                              <input
                                type="text"
                                value={renameValue}
                                onChange={(e) => setRenameValue(e.target.value)}
                                autoFocus
                                onKeyDown={(e) => {
                                  if (e.key === 'Escape') {
                                    setRenamingCollection(null);
                                    setRenameValue('');
                                  }
                                }}
                                className="w-48 rounded border border-indigo-500/70 bg-zinc-950 px-2 py-0.5 font-mono text-xs text-zinc-100 focus:outline-none"
                              />
                              <button
                                type="submit"
                                title="Save name"
                                disabled={
                                  !renameValue.trim() ||
                                  renameColMutation.isPending
                                }
                                className="rounded p-1 text-emerald-400 hover:bg-zinc-800 disabled:opacity-50"
                              >
                                <Check className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                title="Cancel"
                                onClick={() => {
                                  setRenamingCollection(null);
                                  setRenameValue('');
                                }}
                                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                              >
                                <X className="h-3.5 w-3.5" />
                              </button>
                            </form>
                          ) : (
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() =>
                                  toggleCollectionExpanded(col.collection_name)
                                }
                                className="inline-flex items-center gap-1.5 text-left text-indigo-300 hover:text-indigo-200"
                              >
                                {isExpanded ? (
                                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
                                ) : (
                                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
                                )}
                                <span>{col.collection_name}</span>
                              </button>
                              {isExperimentCol && (
                                <span className="rounded border border-indigo-500/40 bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-indigo-300">
                                  Exp
                                </span>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 pr-4">
                          <span
                            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                              col.vector_backend === 'chroma'
                                ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                                : col.vector_backend === 'qdrant'
                                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                                  : 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                            }`}
                          >
                            {col.vector_backend === 'chroma'
                              ? 'chroma · HNSW'
                              : col.vector_backend === 'qdrant'
                                ? 'qdrant local · exact'
                                : 'numpy · exact'}
                          </span>
                        </td>
                        <td className="py-2.5 pr-4">{col.embedding_model}</td>
                        <td className="py-2.5 pr-4">{col.dimensions}</td>
                        <td className="py-2.5 pr-4">{col.vector_count}</td>
                        <td className="py-2.5 pr-4">
                          <button
                            type="button"
                            onClick={() =>
                              toggleCollectionExpanded(col.collection_name)
                            }
                            className="rounded border border-zinc-700/80 bg-zinc-950 px-2 py-0.5 font-sans text-[11px] text-zinc-300 hover:border-indigo-500/60 hover:text-indigo-200"
                          >
                            {col.document_ids.length} doc
                            {col.document_ids.length === 1 ? '' : 's'}
                          </button>
                        </td>
                        <td className="py-2.5 text-right">
                          {isExperimentCol ? (
                            <span
                              title="Managed on the Experiments page"
                              className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-sans text-[10px] text-zinc-500"
                            >
                              read-only
                            </span>
                          ) : (
                            <div className="inline-flex items-center gap-0.5">
                              {!isRenaming && (
                                <button
                                  type="button"
                                  title="Rename collection"
                                  onClick={() => {
                                    renameColMutation.reset();
                                    setRenamingCollection(col.collection_name);
                                    setRenameValue(col.collection_name);
                                  }}
                                  className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-indigo-300"
                                >
                                  <Pencil className="h-3.5 w-3.5" />
                                </button>
                              )}
                              <button
                                type="button"
                                title="Delete entire collection"
                                onClick={() =>
                                  deleteColMutation.mutate(col.collection_name)
                                }
                                className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          )}
                        </td>
                      </tr>

                      {isExpanded && (
                        <tr className="bg-zinc-950/60 font-sans">
                          <td colSpan={7} className="px-4 py-3">
                            <div className="space-y-2.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-[11px] font-medium text-zinc-400">
                                  Documents in{' '}
                                  <code className="font-mono text-indigo-300">
                                    {col.collection_name}
                                  </code>{' '}
                                  ({col.document_ids.length})
                                </span>
                                {isExperimentCol ? (
                                  <span className="text-[11px] text-zinc-500">
                                    Managed in Experiments (read-only)
                                  </span>
                                ) : (
                                  <div className="flex items-center gap-2">
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setCheckedDocsByCollection((prev) => ({
                                          ...prev,
                                          [col.collection_name]:
                                            checkedDocs.length ===
                                            col.document_ids.length
                                              ? []
                                              : [...col.document_ids],
                                        }))
                                      }
                                      className="text-[11px] text-zinc-400 hover:text-zinc-200"
                                    >
                                      {checkedDocs.length ===
                                      col.document_ids.length
                                        ? 'Clear all'
                                        : 'Select all'}
                                    </button>
                                    {checkedDocs.length > 0 && (
                                      <button
                                        type="button"
                                        disabled={
                                          batchDeleteDocsMutation.isPending
                                        }
                                        onClick={() =>
                                          batchDeleteDocsMutation.mutate({
                                            collectionName: col.collection_name,
                                            documentIds: checkedDocs,
                                          })
                                        }
                                        className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-950/40 px-2 py-0.5 text-[11px] text-rose-300 hover:bg-rose-900/50 disabled:opacity-50"
                                      >
                                        <Trash2 className="h-3 w-3" />
                                        Remove selected ({checkedDocs.length})
                                      </button>
                                    )}
                                  </div>
                                )}
                              </div>

                              <div className="grid max-h-48 grid-cols-1 gap-1.5 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
                                {col.document_ids.map((docId) => {
                                  const meta = docMetaById[docId];
                                  const label = meta?.filename ?? docId;
                                  const subtitle = meta
                                    ? `${docId.slice(0, 10)} · ${meta.chunking_strategy} · ${meta.min_tokens}–${meta.max_tokens}t · ovl ${meta.overlap} · ${meta.chunk_count} chunks`
                                    : docId;
                                  const isChecked =
                                    checkedDocs.includes(docId);
                                  return (
                                    <div
                                      key={docId}
                                      className="flex items-center justify-between gap-2 rounded border border-zinc-800/90 bg-zinc-900/60 px-2.5 py-1.5"
                                    >
                                      {isExperimentCol ? (
                                        <div
                                          title={`${label} (${subtitle})`}
                                          className="min-w-0 flex-1"
                                        >
                                          <div className="truncate text-xs text-zinc-300">
                                            {label}
                                          </div>
                                          <div className="truncate font-mono text-[10px] text-zinc-500">
                                            {subtitle}
                                          </div>
                                        </div>
                                      ) : (
                                        <>
                                          <label
                                            title={`${label} (${subtitle})`}
                                            className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 text-xs text-zinc-200"
                                          >
                                            <input
                                              type="checkbox"
                                              checked={isChecked}
                                              onChange={() =>
                                                toggleCollectionDocChecked(
                                                  col.collection_name,
                                                  docId,
                                                )
                                              }
                                              className="accent-indigo-500"
                                            />
                                            <div className="min-w-0">
                                              <div className="truncate">
                                                {label}
                                              </div>
                                              <div className="truncate font-mono text-[10px] text-zinc-500">
                                                {subtitle}
                                              </div>
                                            </div>
                                          </label>
                                          <button
                                            type="button"
                                            title={`Remove ${label}`}
                                            disabled={
                                              deleteColDocMutation.isPending ||
                                              batchDeleteDocsMutation.isPending
                                            }
                                            onClick={() =>
                                              deleteColDocMutation.mutate({
                                                collectionName:
                                                  col.collection_name,
                                                documentId: docId,
                                              })
                                            }
                                            className="shrink-0 rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400 disabled:opacity-40"
                                          >
                                            <Trash2 className="h-3 w-3" />
                                          </button>
                                        </>
                                      )}
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
