import { Fragment, useMemo, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Play,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import {
  deleteCollection,
  deleteDocumentFromCollection,
  generateEmbeddings,
  listCollections,
  listDocuments,
  listEmbeddingModels,
} from '../services/api';

function formatBytes(bytes: number | null): string {
  if (!bytes) return '—';
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  return `${mb.toFixed(0)} MB`;
}

export function ModelsPage() {
  const queryClient = useQueryClient();
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [collectionName, setCollectionName] = useState<string>('');
  const [collectionMode, setCollectionMode] = useState<'append' | 'new'>('append');
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [expandedCollections, setExpandedCollections] = useState<string[]>([]);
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

  const models = modelsQuery.data?.models ?? [];
  const documents = useMemo(
    () => docsQuery.data?.documents ?? [],
    [docsQuery.data?.documents],
  );
  const docNameById = useMemo(() => {
    const map: Record<string, string> = {};
    for (const doc of documents) {
      map[doc.document_id] = doc.filename;
    }
    return map;
  }, [documents]);
  const collections = collectionsQuery.data?.collections ?? [];

  const activeModel = selectedModel || models[0]?.name || '';

  const toggleDoc = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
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
    if (!activeModel) return;
    embedMutation.mutate({
      model: activeModel,
      documentIds: selectedDocIds.length > 0 ? selectedDocIds : undefined,
      collectionName: collectionName || undefined,
      createNewCollection: !collectionName.trim() && collectionMode === 'new',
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
            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {models.map((m) => {
                const isSelected = m.name === activeModel;
                return (
                  <button
                    key={m.name}
                    type="button"
                    onClick={() => setSelectedModel(m.name)}
                    className={`w-full rounded-md border p-3 text-left transition-colors ${
                      isSelected
                        ? 'border-indigo-500/60 bg-indigo-500/10'
                        : 'border-zinc-800 bg-zinc-950/50 hover:border-zinc-700'
                    }`}
                  >
                    <div className="font-mono text-xs font-medium text-zinc-100">
                      {m.name}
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
        </div>

        <form
          onSubmit={handleGenerate}
          className="lg:col-span-7 rounded-lg border border-zinc-800 bg-zinc-900/50 p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-medium text-zinc-200">
              Generate Chunk Embeddings
            </h2>

            <div
              title={
                collectionName.trim()
                  ? 'Clear custom collection name to use auto-naming'
                  : 'Choose whether auto-named runs append or create a new collection'
              }
              className={`inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-0.5 text-[11px] transition-opacity ${
                collectionName.trim() ? 'pointer-events-none opacity-45' : ''
              }`}
            >
              <button
                type="button"
                onClick={() => setCollectionMode('append')}
                className={`rounded px-2 py-1 transition-colors ${
                  collectionMode === 'append'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Append to model
              </button>
              <button
                type="button"
                onClick={() => setCollectionMode('new')}
                className={`rounded px-2 py-1 transition-colors ${
                  collectionMode === 'new'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                New collection
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Collection name (optional)
              </label>
              <input
                type="text"
                value={collectionName}
                onChange={(e) => setCollectionName(e.target.value)}
                placeholder={
                  collectionMode === 'new'
                    ? 'Auto-created as new collection'
                    : 'Auto-named from model (append)'
                }
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200 placeholder:text-zinc-600"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-zinc-400 mb-1.5">
                Embedding model
              </label>
              <select
                value={activeModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={models.length === 0}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-200"
              >
                {models.length === 0 ? (
                  <option value="">No Ollama models available</option>
                ) : (
                  models.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name}
                    </option>
                  ))
                )}
              </select>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-medium text-zinc-400">
                Documents to embed ({selectedDocIds.length === 0 ? 'all ingested' : `${selectedDocIds.length} selected`})
              </label>
              {selectedDocIds.length > 0 && (
                <button
                  type="button"
                  onClick={() => setSelectedDocIds([])}
                  className="text-[11px] text-indigo-400 hover:underline"
                >
                  Clear selection (use all)
                </button>
              )}
            </div>

            {documents.length === 0 ? (
              <div className="rounded-md border border-dashed border-zinc-800 p-3 text-xs text-zinc-500">
                No documents uploaded yet. Upload Markdown files in the Documents tab first.
              </div>
            ) : (
              <div className="flex flex-wrap gap-2">
                {documents.map((doc) => {
                  const checked = selectedDocIds.includes(doc.document_id);
                  return (
                    <button
                      key={doc.document_id}
                      type="button"
                      onClick={() => toggleDoc(doc.document_id)}
                      className={`rounded-md border px-2.5 py-1 text-xs transition-colors ${
                        checked
                          ? 'border-indigo-500 bg-indigo-500/15 text-indigo-200'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700'
                      }`}
                    >
                      {doc.filename} ({doc.chunk_count})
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
              disabled={!activeModel || documents.length === 0 || embedMutation.isPending}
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
                  const checkedDocs =
                    checkedDocsByCollection[col.collection_name] ?? [];
                  return (
                    <Fragment key={col.collection_name}>
                      <tr className="text-zinc-200">
                        <td className="py-2.5 pr-4">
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
                        </td>
                      </tr>

                      {isExpanded && (
                        <tr className="bg-zinc-950/60 font-sans">
                          <td colSpan={6} className="px-4 py-3">
                            <div className="space-y-2.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-[11px] font-medium text-zinc-400">
                                  Documents in{' '}
                                  <code className="font-mono text-indigo-300">
                                    {col.collection_name}
                                  </code>{' '}
                                  ({col.document_ids.length})
                                </span>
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
                              </div>

                              <div className="grid max-h-48 grid-cols-1 gap-1.5 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
                                {col.document_ids.map((docId) => {
                                  const label = docNameById[docId] ?? docId;
                                  const isChecked =
                                    checkedDocs.includes(docId);
                                  return (
                                    <div
                                      key={docId}
                                      className="flex items-center justify-between gap-2 rounded border border-zinc-800/90 bg-zinc-900/60 px-2.5 py-1.5"
                                    >
                                      <label
                                        title={label}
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
                                        <span className="truncate">{label}</span>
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
                                            collectionName: col.collection_name,
                                            documentId: docId,
                                          })
                                        }
                                        className="shrink-0 rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400 disabled:opacity-40"
                                      >
                                        <Trash2 className="h-3 w-3" />
                                      </button>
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
