import { useEffect, useMemo, useRef, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Loader2,
  Search,
  Sparkles,
  X,
} from 'lucide-react';
import { VectorPlot } from '../components/VectorPlot';
import { PLOT_PALETTE } from '../constants/palette';
import {
  fetchProjection,
  fetchVectorChunkDetail,
  generateRagAnswer,
  listCollections,
  listEmbeddingModels,
  searchVectors,
} from '../services/api';
import type {
  GenerateResponse,
  ProjectionAlgorithm,
  SearchResponse,
} from '../types/api';

const TOP_K_OPTIONS = [5, 10, 15, 20] as const;

type InspectorTab = 'rankings' | 'answer';

export function SemanticSearchPage() {
  const [selectedCollection, setSelectedCollection] = useState<string>('');
  const [algorithm, setAlgorithm] = useState<ProjectionAlgorithm>('pca');
  const [dimensions, setDimensions] = useState<2 | 3>(2);
  const [topK, setTopK] = useState<number>(10);
  const [showLabels, setShowLabels] = useState<boolean>(false);
  const [queryInput, setQueryInput] = useState<string>('');
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [ragResult, setRagResult] = useState<GenerateResponse | null>(null);
  const [selectedLlmModel, setSelectedLlmModel] = useState<string>('');
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('rankings');
  const [showContextUsed, setShowContextUsed] = useState<boolean>(false);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  const resultCardRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
  });

  const collections = collectionsQuery.data?.collections ?? [];
  const activeCollection =
    selectedCollection || collections[0]?.collection_name || '';

  const ollamaModels = useMemo(
    () => modelsQuery.data?.models ?? [],
    [modelsQuery.data?.models],
  );
  const defaultLlmModel = useMemo(() => {
    const nonEmbed = ollamaModels.find(
      (m) => !m.name.toLowerCase().includes('embed'),
    );
    return nonEmbed?.name ?? ollamaModels[0]?.name ?? '';
  }, [ollamaModels]);
  const activeLlmModel = selectedLlmModel || defaultLlmModel;

  const projectionQuery = useQuery({
    queryKey: ['projection', activeCollection, algorithm, dimensions],
    queryFn: () =>
      fetchProjection({
        collectionName: activeCollection,
        algorithm,
        dimensions,
      }),
    enabled: Boolean(activeCollection),
  });

  const searchMutation = useMutation({
    mutationFn: (params: {
      collectionName: string;
      query: string;
      topK: number;
      algorithm: ProjectionAlgorithm;
      dimensions: 2 | 3;
    }) => searchVectors(params),
    onSuccess: (data) => {
      setSearchResult(data);
      setRagResult(null);
      setShowContextUsed(false);
      setSelectedChunkId(data.results[0]?.chunk_id ?? null);
    },
  });

  const generateMutation = useMutation({
    mutationFn: generateRagAnswer,
    onSuccess: (data) => {
      setRagResult(data);
      setInspectorTab('answer');
    },
  });

  const matchedIds = useMemo(
    () => new Set(searchResult?.results.map((r) => r.chunk_id) ?? []),
    [searchResult],
  );

  // If the user clicks a background point that wasn't in Top K, fetch its detail
  const fallbackDetailQuery = useQuery({
    queryKey: ['vector-detail', activeCollection, selectedChunkId],
    queryFn: () => fetchVectorChunkDetail(selectedChunkId!, activeCollection),
    enabled: Boolean(
      activeCollection && selectedChunkId && !matchedIds.has(selectedChunkId),
    ),
  });

  const points = useMemo(
    () => projectionQuery.data?.points ?? [],
    [projectionQuery.data?.points],
  );

  const { docColorMap, docShapeIndexMap } = useMemo(() => {
    const uniqueDocIds = Array.from(new Set(points.map((p) => p.document_id)));
    const colors: Record<string, string> = {};
    const shapes: Record<string, number> = {};
    uniqueDocIds.forEach((docId, idx) => {
      colors[docId] = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      shapes[docId] = idx;
    });
    return { docColorMap: colors, docShapeIndexMap: shapes };
  }, [points]);

  // Keep search result projection aligned if user switches PCA/UMAP or 2D/3D
  const runSearch = (
    overrideAlgorithm?: ProjectionAlgorithm,
    overrideDimensions?: 2 | 3,
  ) => {
    const trimmed = queryInput.trim();
    if (!activeCollection || !trimmed) return;
    searchMutation.mutate({
      collectionName: activeCollection,
      query: trimmed,
      topK,
      algorithm: overrideAlgorithm ?? algorithm,
      dimensions: overrideDimensions ?? dimensions,
    });
  };

  const handleGenerateAnswer = () => {
    if (!searchResult || !activeLlmModel) return;
    generateMutation.mutate({
      collectionName: searchResult.collection_name,
      query: searchResult.query,
      llmModel: activeLlmModel,
      topK: searchResult.results.length,
      chunkIds: searchResult.results.map((r) => r.chunk_id),
    });
  };

  useEffect(() => {
    if (!selectedChunkId || inspectorTab !== 'rankings') return;
    const card = resultCardRefs.current[selectedChunkId];
    if (card) {
      card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }, [selectedChunkId, inspectorTab]);

  const activeSearchMatches = useMemo(
    () =>
      searchResult?.results.map((r) => ({
        chunk_id: r.chunk_id,
        rank: r.rank,
        similarity_score: r.similarity_score,
      })),
    [searchResult],
  );

  const activeQueryPoint = useMemo(() => {
    if (!searchResult) return null;
    return {
      x: searchResult.query_point.x,
      y: searchResult.query_point.y,
      z: searchResult.query_point.z,
      query: searchResult.query,
    };
  }, [searchResult]);

  const selectedMatch = useMemo(
    () =>
      searchResult?.results.find((r) => r.chunk_id === selectedChunkId) ?? null,
    [searchResult, selectedChunkId],
  );

  return (
    <div className="flex h-[calc(100vh-3rem)] flex-col gap-4 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
            Semantic Search &amp; RAG
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Retrieve nearest chunks in high-dimensional space, inspect matches, and generate grounded answers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={activeCollection}
            onChange={(e) => {
              setSelectedCollection(e.target.value);
              setSearchResult(null);
              setRagResult(null);
              setSelectedChunkId(null);
            }}
            disabled={collections.length === 0}
            className="rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 font-mono text-xs text-zinc-200"
          >
            {collections.length === 0 ? (
              <option value="">No collections</option>
            ) : (
              collections.map((c) => (
                <option key={c.collection_name} value={c.collection_name}>
                  {c.collection_name} ({c.vector_count})
                </option>
              ))
            )}
          </select>

          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            aria-label="Top K results"
            className="rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-xs text-zinc-200"
          >
            {TOP_K_OPTIONS.map((k) => (
              <option key={k} value={k}>
                Top {k}
              </option>
            ))}
          </select>

          <div className="inline-flex rounded-md border border-zinc-700 bg-zinc-900 p-0.5 text-xs">
            {(['pca', 'umap'] as const).map((alg) => (
              <button
                key={alg}
                type="button"
                onClick={() => {
                  setAlgorithm(alg);
                  if (searchResult && queryInput.trim()) {
                    runSearch(alg, dimensions);
                  }
                }}
                className={`rounded px-2.5 py-1 font-mono uppercase transition-colors ${
                  algorithm === alg
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {alg}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-md border border-zinc-700 bg-zinc-900 p-0.5 text-xs">
            {([2, 3] as const).map((dim) => (
              <button
                key={dim}
                type="button"
                onClick={() => {
                  setDimensions(dim);
                  if (searchResult && queryInput.trim()) {
                    runSearch(algorithm, dim);
                  }
                }}
                className={`rounded px-2.5 py-1 font-mono transition-colors ${
                  dimensions === dim
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {dim}D
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowLabels((prev) => !prev)}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              showLabels
                ? 'border-indigo-500/60 bg-indigo-600/20 text-indigo-200'
                : 'border-zinc-700 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            Labels {showLabels ? 'On' : 'Off'}
          </button>
        </div>
      </div>

      {/* Query input bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          runSearch();
        }}
        className="flex flex-wrap items-center gap-2"
      >
        <div className="relative min-w-[260px] flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
          <input
            type="text"
            value={queryInput}
            onChange={(e) => setQueryInput(e.target.value)}
            placeholder={
              activeCollection
                ? 'Ask a question or enter a concept to search the vector space...'
                : 'Generate an embedding collection first in Model Config...'
            }
            disabled={!activeCollection}
            className="w-full rounded-lg border border-zinc-700/90 bg-zinc-900/80 py-2.5 pl-9 pr-9 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-indigo-500 focus:outline-none disabled:opacity-50"
          />
          {queryInput && (
            <button
              type="button"
              onClick={() => {
                setQueryInput('');
                setSearchResult(null);
                setRagResult(null);
                setSelectedChunkId(null);
              }}
              aria-label="Clear search"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <button
          type="submit"
          disabled={
            !activeCollection ||
            !queryInput.trim() ||
            searchMutation.isPending
          }
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {searchMutation.isPending ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Sparkles className="h-4 w-4" />
          )}
          Search
        </button>

        <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/60 p-1">
          <select
            value={activeLlmModel}
            onChange={(e) => setSelectedLlmModel(e.target.value)}
            disabled={ollamaModels.length === 0}
            aria-label="LLM model"
            className="max-w-48 rounded bg-transparent px-2 py-1 font-mono text-xs text-zinc-200 focus:outline-none disabled:opacity-50"
          >
            {ollamaModels.length === 0 ? (
              <option value="">No Ollama models</option>
            ) : (
              ollamaModels.map((m) => (
                <option key={m.name} value={m.name} className="bg-zinc-900">
                  {m.name}
                </option>
              ))
            )}
          </select>

          <button
            type="button"
            onClick={handleGenerateAnswer}
            disabled={
              !searchResult ||
              searchResult.results.length === 0 ||
              !activeLlmModel ||
              generateMutation.isPending
            }
            className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {generateMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Bot className="h-3.5 w-3.5" />
            )}
            Generate Answer
          </button>
        </div>
      </form>

      {(searchMutation.isError || generateMutation.isError) && (
        <div className="rounded-md border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
          {searchMutation.error?.message || generateMutation.error?.message}
        </div>
      )}

      {!activeCollection ? (
        <div className="flex flex-1 flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-900/30 p-12 text-center">
          <Search className="mx-auto h-8 w-8 text-zinc-600" />
          <p className="mt-3 text-sm text-zinc-300">
            No vector collections found yet.
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            Upload Markdown files in Documents, then generate embeddings in Model Config.
          </p>
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col gap-4 lg:flex-row">
          {/* Interactive vector graph */}
          <div className="h-full min-h-0 min-w-0 flex-1 rounded-lg border border-zinc-800/80 bg-zinc-950/90 p-2 shadow-inner">
            {projectionQuery.isLoading ? (
              <div className="flex h-full items-center justify-center text-xs text-zinc-500">
                Loading {algorithm.toUpperCase()} {dimensions}D space...
              </div>
            ) : projectionQuery.isError ? (
              <div className="flex h-full items-center justify-center text-xs text-rose-400">
                {projectionQuery.error.message}
              </div>
            ) : (
              <VectorPlot
                points={points}
                dimensions={dimensions}
                algorithm={algorithm}
                selectedChunkId={selectedChunkId}
                onSelectChunk={setSelectedChunkId}
                revisionKey={`${activeCollection}-${algorithm}`}
                showLabels={showLabels}
                docColorMap={docColorMap}
                docShapeIndexMap={docShapeIndexMap}
                queryPoint={activeQueryPoint}
                searchMatches={activeSearchMatches}
              />
            )}
          </div>

          {/* Synchronised Retrieval Inspector & RAG Answer Panel */}
          <aside className="flex h-80 shrink-0 flex-col rounded-lg border border-zinc-800 bg-zinc-900/45 lg:h-full lg:w-[26rem]">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2.5">
              <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-950/80 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setInspectorTab('rankings')}
                  className={`rounded px-2.5 py-1 font-medium transition-colors ${
                    inspectorTab === 'rankings'
                      ? 'bg-zinc-800 text-zinc-100'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  Rankings{searchResult ? ` (${searchResult.results.length})` : ''}
                </button>
                <button
                  type="button"
                  onClick={() => setInspectorTab('answer')}
                  className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium transition-colors ${
                    inspectorTab === 'answer'
                      ? 'bg-zinc-800 text-zinc-100'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  RAG Answer
                  {ragResult && (
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  )}
                </button>
              </div>

              {searchResult && (
                <div className="flex items-center gap-2 font-mono text-[10px] text-zinc-400">
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-emerald-400" />
                    1–3
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-amber-400" />
                    4+
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rotate-45 bg-cyan-400" />
                    Query
                  </span>
                </div>
              )}
            </div>

            {inspectorTab === 'rankings' ? (
              !searchResult ? (
                <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-xs text-zinc-500">
                  <p className="text-zinc-400">Run a query to inspect nearest chunks.</p>
                  <p className="mt-1">
                    The query will be projected into the existing space and its Top K matches will highlight.
                  </p>
                </div>
              ) : searchResult.results.length === 0 ? (
                <div className="flex flex-1 items-center justify-center p-6 text-xs text-zinc-500">
                  No matching vectors found.
                </div>
              ) : (
                <div className="flex min-h-0 flex-1 flex-col">
                  <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
                    {searchResult.results.map((item) => {
                      const isSelected = item.chunk_id === selectedChunkId;
                      const isTop3 = item.rank <= 3;
                      return (
                        <button
                          key={item.chunk_id}
                          ref={(node) => {
                            resultCardRefs.current[item.chunk_id] = node;
                          }}
                          type="button"
                          onClick={() => setSelectedChunkId(item.chunk_id)}
                          className={`w-full rounded-lg border p-3 text-left transition-colors ${
                            isSelected
                              ? 'border-indigo-500/70 bg-indigo-950/35'
                              : 'border-zinc-800/90 bg-zinc-950/60 hover:border-zinc-700'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex min-w-0 items-center gap-2">
                              <span
                                className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                  isTop3
                                    ? 'border-emerald-500/30 bg-emerald-500/20 text-emerald-300'
                                    : 'border-amber-500/30 bg-amber-500/20 text-amber-300'
                                }`}
                              >
                                #{item.rank}
                              </span>
                              <span className="truncate text-xs font-medium text-zinc-100">
                                {item.heading || item.filename}
                              </span>
                            </div>
                            <span className="shrink-0 font-mono text-[11px] text-zinc-300">
                              {item.similarity_score.toFixed(3)}
                            </span>
                          </div>

                          <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-zinc-500">
                            <span className="truncate">{item.filename}</span>
                            <span>·</span>
                            <span>
                              Chunk #{item.chunk_index} (L{item.start_line}–{item.end_line})
                            </span>
                          </div>

                          <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-zinc-400">
                            {item.text_preview}
                          </p>
                        </button>
                      );
                    })}
                  </div>

                  {(selectedMatch || fallbackDetailQuery.data) && (
                    <div className="max-h-52 shrink-0 border-t border-zinc-800 bg-zinc-950/90 p-3">
                      <div className="mb-1.5 flex items-center justify-between text-[11px]">
                        <span className="font-medium text-indigo-300">
                          {selectedMatch
                            ? `Rank #${selectedMatch.rank} · Full Chunk`
                            : 'Selected Point (Outside Top K)'}
                        </span>
                        <button
                          type="button"
                          onClick={() => setSelectedChunkId(null)}
                          className="text-zinc-500 hover:text-zinc-200"
                        >
                          Close
                        </button>
                      </div>
                      <pre className="max-h-36 overflow-y-auto whitespace-pre-wrap rounded border border-zinc-800 bg-zinc-900/70 p-2.5 font-sans text-xs leading-relaxed text-zinc-200">
                        {selectedMatch?.text ?? fallbackDetailQuery.data?.text}
                      </pre>
                    </div>
                  )}
                </div>
              )
            ) : generateMutation.isPending ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-2 p-6 text-center text-xs text-zinc-400">
                <Loader2 className="h-5 w-5 animate-spin text-emerald-400" />
                <p>Generating grounded answer with {activeLlmModel}...</p>
              </div>
            ) : !ragResult ? (
              <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-xs text-zinc-500">
                <Bot className="mb-2 h-7 w-7 text-zinc-600" />
                <p className="text-zinc-300">No generated answer yet.</p>
                <p className="mt-1">
                  Run a search first, then click <strong className="text-zinc-200">Generate Answer</strong> to synthesize a response from the retrieved chunks.
                </p>
              </div>
            ) : (
              <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 text-xs">
                <div className="space-y-2">
                  <div className="flex items-center justify-between font-mono text-[10px] text-zinc-400">
                    <span>Model: {ragResult.llm_model}</span>
                    <span>
                      Cited: {ragResult.cited_indices.length} / {ragResult.citations.length} chunks
                    </span>
                  </div>
                  <div className="whitespace-pre-wrap rounded-lg border border-zinc-800 bg-zinc-950/75 p-3.5 text-xs leading-relaxed text-zinc-100">
                    {ragResult.answer}
                  </div>
                </div>

                {/* Verifiable source citations */}
                <div className="space-y-2">
                  <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                    Source Citations
                  </h3>
                  <div className="space-y-1.5">
                    {ragResult.citations.map((cit) => {
                      const isCited = ragResult.cited_indices.includes(
                        cit.citation_index,
                      );
                      const isSelected = cit.chunk_id === selectedChunkId;
                      return (
                        <button
                          key={cit.chunk_id}
                          type="button"
                          onClick={() => setSelectedChunkId(cit.chunk_id)}
                          className={`flex w-full items-start gap-2 rounded-md border p-2 text-left transition-colors ${
                            isSelected
                              ? 'border-indigo-500/70 bg-indigo-950/35'
                              : isCited
                                ? 'border-emerald-500/35 bg-emerald-950/20 hover:border-emerald-500/60'
                                : 'border-zinc-800 bg-zinc-950/50 opacity-75 hover:opacity-100'
                          }`}
                        >
                          <span
                            className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                              isCited
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : 'bg-zinc-800 text-zinc-400'
                            }`}
                          >
                            [{cit.citation_index}]
                          </span>
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="truncate font-medium text-zinc-200">
                                {cit.heading || cit.filename}
                              </span>
                              <span className="shrink-0 font-mono text-[10px] text-zinc-500">
                                {isCited ? 'cited' : 'context'}
                              </span>
                            </div>
                            <div className="truncate font-mono text-[10px] text-zinc-500">
                              {cit.filename} · Chunk #{cit.chunk_index} (L{cit.start_line}–{cit.end_line})
                            </div>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Expandable context inspector */}
                <div className="border-t border-zinc-800 pt-3">
                  <button
                    type="button"
                    onClick={() => setShowContextUsed((prev) => !prev)}
                    className="flex w-full items-center justify-between text-[11px] font-medium text-zinc-400 hover:text-zinc-200"
                  >
                    <span>Inspect Exact Context Sent to LLM</span>
                    {showContextUsed ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {showContextUsed && (
                    <pre className="mt-2 max-h-60 overflow-y-auto whitespace-pre-wrap rounded-md border border-zinc-800 bg-zinc-950 p-2.5 font-mono text-[10px] leading-relaxed text-zinc-400">
                      {ragResult.context_used}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
