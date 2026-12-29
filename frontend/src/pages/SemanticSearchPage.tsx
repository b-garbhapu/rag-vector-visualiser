import { useEffect, useMemo, useRef, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Loader2,
  Search,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { VectorPlot } from '../components/VectorPlot';
import { VoiceInputButton } from '../components/VoiceInputButton';
import { PLOT_PALETTE } from '../constants/palette';
import {
  clearSearchHistory,
  deleteSearchHistoryEntry,
  fetchProjection,
  fetchSearchHistory,
  fetchVectorChunkDetail,
  listCollections,
  listEmbeddingModels,
  replaySearchHistoryEntry,
  searchVectors,
  streamRagAnswer,
} from '../services/api';
import type {
  GenerateResponse,
  ProjectionAlgorithm,
  SearchHistoryEntry,
  SearchMode,
  SearchResponse,
  StreamGenerationStats,
} from '../types/api';
import { partitionOllamaModels } from '../utils/models';

const TOP_K_OPTIONS = [5, 10, 15, 20] as const;

type InspectorTab = 'rankings' | 'answer' | 'history';

const searchStateCache: {
  selectedCollection: string;
  algorithm: ProjectionAlgorithm;
  dimensions: 2 | 3;
  topK: number;
  minSimilarity: number;
  searchMode: SearchMode;
  hybridAlpha: number;
  showLabels: boolean;
  queryInput: string;
  searchResult: SearchResponse | null;
  ragResult: GenerateResponse | null;
  selectedLlmModel: string;
  inspectorTab: InspectorTab;
  selectedChunkId: string | null;
} = {
  selectedCollection: '',
  algorithm: 'pca',
  dimensions: 2,
  topK: 10,
  minSimilarity: 0,
  searchMode: 'vector',
  hybridAlpha: 0.7,
  showLabels: false,
  queryInput: '',
  searchResult: null,
  ragResult: null,
  selectedLlmModel: '',
  inspectorTab: 'rankings',
  selectedChunkId: null,
};

export function SemanticSearchPage() {
  const [selectedCollection, setSelectedCollection] = useState<string>(
    searchStateCache.selectedCollection,
  );
  const [algorithm, setAlgorithm] = useState<ProjectionAlgorithm>(
    searchStateCache.algorithm,
  );
  const [dimensions, setDimensions] = useState<2 | 3>(
    searchStateCache.dimensions,
  );
  const [topK, setTopK] = useState<number>(searchStateCache.topK);
  const [minSimilarity, setMinSimilarity] = useState<number>(
    searchStateCache.minSimilarity,
  );
  const [searchMode, setSearchMode] = useState<SearchMode>(
    searchStateCache.searchMode,
  );
  const [hybridAlpha, setHybridAlpha] = useState<number>(
    searchStateCache.hybridAlpha,
  );
  const [showLabels, setShowLabels] = useState<boolean>(
    searchStateCache.showLabels,
  );
  const [queryInput, setQueryInput] = useState<string>(
    searchStateCache.queryInput,
  );
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(
    searchStateCache.searchResult,
  );
  const [ragResult, setRagResult] = useState<GenerateResponse | null>(
    searchStateCache.ragResult,
  );
  const [selectedLlmModel, setSelectedLlmModel] = useState<string>(
    searchStateCache.selectedLlmModel,
  );
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>(
    searchStateCache.inspectorTab,
  );
  const [showContextUsed, setShowContextUsed] = useState<boolean>(false);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(
    searchStateCache.selectedChunkId,
  );
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [streamStage, setStreamStage] = useState<
    'idle' | 'context' | 'model' | 'generating' | 'done'
  >('idle');
  const [streamMessage, setStreamMessage] = useState<string>('');
  const [streamText, setStreamText] = useState<string>('');
  const [streamElapsedMs, setStreamElapsedMs] = useState<number>(0);
  const [streamStats, setStreamStats] = useState<StreamGenerationStats | null>(
    null,
  );
  const [streamError, setStreamError] = useState<string | null>(null);
  const [hoveredHistory, setHoveredHistory] = useState<{
    entry: SearchHistoryEntry;
    top: number;
    left: number;
  } | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const streamStartRef = useRef<number>(0);

  useEffect(() => {
    if (!isStreaming) return;
    const id = window.setInterval(() => {
      setStreamElapsedMs(Date.now() - streamStartRef.current);
    }, 100);
    return () => window.clearInterval(id);
  }, [isStreaming]);

  useEffect(() => {
    return () => {
      streamAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    searchStateCache.selectedCollection = selectedCollection;
    searchStateCache.algorithm = algorithm;
    searchStateCache.dimensions = dimensions;
    searchStateCache.topK = topK;
    searchStateCache.minSimilarity = minSimilarity;
    searchStateCache.searchMode = searchMode;
    searchStateCache.hybridAlpha = hybridAlpha;
    searchStateCache.showLabels = showLabels;
    searchStateCache.queryInput = queryInput;
    searchStateCache.searchResult = searchResult;
    searchStateCache.ragResult = ragResult;
    searchStateCache.selectedLlmModel = selectedLlmModel;
    searchStateCache.inspectorTab = inspectorTab;
    searchStateCache.selectedChunkId = selectedChunkId;
  }, [
    selectedCollection,
    algorithm,
    dimensions,
    topK,
    minSimilarity,
    searchMode,
    hybridAlpha,
    showLabels,
    queryInput,
    searchResult,
    ragResult,
    selectedLlmModel,
    inspectorTab,
    selectedChunkId,
  ]);

  const resultCardRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
  });

  const historyQuery = useQuery({
    queryKey: ['search-history'],
    queryFn: fetchSearchHistory,
  });

  const collections = collectionsQuery.data?.collections ?? [];
  const activeCollection =
    selectedCollection || collections[0]?.collection_name || '';

  const ollamaModels = useMemo(
    () => modelsQuery.data?.models ?? [],
    [modelsQuery.data?.models],
  );
  const { completionModels, unclassifiedModels } = useMemo(
    () => partitionOllamaModels(ollamaModels),
    [ollamaModels],
  );
  const selectableLlmModels = useMemo(
    () => [...completionModels, ...unclassifiedModels],
    [completionModels, unclassifiedModels],
  );
  const activeLlmModel =
    selectedLlmModel || selectableLlmModels[0]?.name || '';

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
      minSimilarity: number;
      searchMode: SearchMode;
      hybridAlpha: number;
    }) => searchVectors(params),
    onSuccess: (data) => {
      setSearchResult(data);
      setRagResult(null);
      setShowContextUsed(false);
      setSelectedChunkId(data.results[0]?.chunk_id ?? null);
      void historyQuery.refetch();
    },
  });

  const replayMutation = useMutation({
    mutationFn: (entryId: string) => replaySearchHistoryEntry(entryId),
    onSuccess: (data) => {
      const s = data.search;
      streamAbortRef.current?.abort();
      setIsStreaming(false);
      setStreamStage('idle');
      setStreamText('');
      setStreamStats(data.stats ?? null);
      setStreamElapsedMs(data.stats?.total_duration_ms ?? 0);
      setStreamError(null);
      setSelectedCollection(s.collection_name);
      setQueryInput(s.query);
      setSearchMode(s.search_mode);
      setHybridAlpha(s.hybrid_alpha);
      setAlgorithm(s.algorithm);
      setDimensions(s.dimensions === 3 ? 3 : 2);
      setSearchResult(s);
      setRagResult(data.generated_answer);
      setShowContextUsed(false);
      setSelectedChunkId(s.results[0]?.chunk_id ?? null);
      setInspectorTab(data.generated_answer ? 'answer' : 'rankings');
    },
  });

  const filteredResults = useMemo(
    () =>
      searchResult
        ? searchResult.results.filter(
            (r) => minSimilarity === 0 || r.similarity_score >= minSimilarity,
          )
        : [],
    [searchResult, minSimilarity],
  );

  const matchedIds = useMemo(
    () => new Set(filteredResults.map((r) => r.chunk_id)),
    [filteredResults],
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
      // Fetch full Top-K so the Min sim slider can filter up & down in real time
      minSimilarity: 0,
      searchMode,
      hybridAlpha,
    });
  };

  const stopStreaming = () => {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setIsStreaming(false);
    setStreamStage('idle');
    setStreamMessage('Stopped.');
  };

  const handleGenerateAnswer = () => {
    if (!searchResult || filteredResults.length === 0 || !activeLlmModel) return;
    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;
    streamStartRef.current = Date.now();

    setIsStreaming(true);
    setStreamStage('context');
    setStreamMessage(`Preparing ${filteredResults.length} chunk(s)...`);
    setStreamText('');
    setStreamElapsedMs(0);
    setStreamStats(null);
    setStreamError(null);
    setRagResult(null);
    setShowContextUsed(false);
    setInspectorTab('answer');

    void streamRagAnswer(
      {
        collectionName: searchResult.collection_name,
        query: searchResult.query,
        llmModel: activeLlmModel,
        topK: filteredResults.length,
        chunkIds: filteredResults.map((r) => r.chunk_id),
        minSimilarity,
        recordHistory: true,
        historyEntryId: searchResult.history_entry_id ?? null,
        searchMode: searchResult.search_mode,
        hybridAlpha: searchResult.hybrid_alpha,
        algorithm: searchResult.algorithm,
        dimensions: searchResult.dimensions === 3 ? 3 : 2,
        queryPoint: searchResult.query_point,
        hits: searchResult.results.map((r) => ({
          chunk_id: r.chunk_id,
          rank: r.rank,
          similarity_score: r.similarity_score,
        })),
      },
      (event) => {
        if (event.type === 'status') {
          setStreamStage(event.stage);
          setStreamMessage(event.message);
        } else if (event.type === 'token') {
          setStreamText((prev) => prev + event.token);
        } else if (event.type === 'done') {
          setStreamElapsedMs(Date.now() - streamStartRef.current);
          setStreamStats(event.stats);
          setStreamStage('done');
          setStreamMessage('Verified citations & saved to History.');
          setRagResult(event.result);
          setIsStreaming(false);
          streamAbortRef.current = null;
          void historyQuery.refetch();
        } else if (event.type === 'error') {
          setStreamError(event.detail);
          setIsStreaming(false);
          setStreamStage('idle');
          streamAbortRef.current = null;
        }
      },
      controller.signal,
    ).catch((err: unknown) => {
      if (controller.signal.aborted) return;
      setStreamError(err instanceof Error ? err.message : 'Streaming failed.');
      setIsStreaming(false);
      setStreamStage('idle');
      streamAbortRef.current = null;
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
      filteredResults.map((r) => ({
        chunk_id: r.chunk_id,
        rank: r.rank,
        similarity_score: r.similarity_score,
      })),
    [filteredResults],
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
    () => filteredResults.find((r) => r.chunk_id === selectedChunkId) ?? null,
    [filteredResults, selectedChunkId],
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

          <div className="inline-flex rounded-md border border-zinc-700 bg-zinc-900 p-0.5 text-xs">
            {(
              [
                { id: 'vector', label: 'Vector' },
                { id: 'bm25', label: 'BM25' },
                { id: 'hybrid', label: 'Hybrid' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setSearchMode(m.id)}
                title={
                  m.id === 'vector'
                    ? 'Pure semantic cosine similarity on original high-D vectors'
                    : m.id === 'bm25'
                      ? 'Pure BM25 keyword matching over chunk text'
                      : 'Hybrid blend: α × vector + (1 − α) × BM25'
                }
                className={`rounded px-2.5 py-1 font-medium transition-colors ${
                  searchMode === m.id
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {searchMode === 'hybrid' && (
            <label
              title="Balance between BM25 keyword weight (0.0) and Vector semantic weight (1.0)"
              className="flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300"
            >
              <span className="whitespace-nowrap font-mono text-[11px] text-zinc-400">
                α
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.1}
                value={hybridAlpha}
                onChange={(e) => setHybridAlpha(Number(e.target.value))}
                aria-label="Hybrid semantic weight"
                className="w-16 accent-emerald-500"
              />
              <span className="w-14 text-right font-mono text-[10px] text-zinc-300">
                {Math.round(hybridAlpha * 100)}V/{Math.round((1 - hybridAlpha) * 100)}K
              </span>
            </label>
          )}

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

          <label
            title="Filter out chunks whose cosine similarity is below this threshold (0 = off)"
            className="flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300"
          >
            <span className="whitespace-nowrap text-[11px] text-zinc-400">
              Min sim
            </span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={minSimilarity}
              onChange={(e) => setMinSimilarity(Number(e.target.value))}
              aria-label="Minimum similarity threshold"
              className="w-20 accent-indigo-500"
            />
            <span className="w-10 text-right font-mono text-[11px] text-zinc-200">
              {minSimilarity === 0 ? 'off' : `≥${minSimilarity.toFixed(2)}`}
            </span>
          </label>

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

        <VoiceInputButton
          disabled={!activeCollection}
          onTranscript={(text) => setQueryInput(text)}
          className="h-[42px] w-[42px] rounded-lg"
        />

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
            disabled={selectableLlmModels.length === 0}
            aria-label="LLM model"
            className="max-w-48 rounded bg-transparent px-2 py-1 font-mono text-xs text-zinc-200 focus:outline-none disabled:opacity-50"
          >
            {selectableLlmModels.length === 0 ? (
              <option value="">No LLM models</option>
            ) : (
              <>
                {completionModels.map((m) => (
                  <option key={m.name} value={m.name} className="bg-zinc-900">
                    {m.name}
                  </option>
                ))}
                {unclassifiedModels.length > 0 && (
                  <optgroup label="Unclassified" className="bg-zinc-900">
                    {unclassifiedModels.map((m) => (
                      <option key={m.name} value={m.name} className="bg-zinc-900">
                        {m.name}
                      </option>
                    ))}
                  </optgroup>
                )}
              </>
            )}
          </select>

          {isStreaming ? (
            <button
              type="button"
              onClick={stopStreaming}
              className="inline-flex items-center gap-1.5 rounded-md bg-rose-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-rose-500"
            >
              <Square className="h-3 w-3 fill-current" />
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={handleGenerateAnswer}
              disabled={
                !searchResult ||
                filteredResults.length === 0 ||
                !activeLlmModel
              }
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Bot className="h-3.5 w-3.5" />
              Generate Answer
            </button>
          )}
        </div>
      </form>

      {(searchMutation.isError || streamError) && (
        <div className="rounded-md border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
          {searchMutation.error?.message || streamError}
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
                  Rankings{searchResult ? ` (${filteredResults.length})` : ''}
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
                <button
                  type="button"
                  onClick={() => setInspectorTab('history')}
                  className={`whitespace-nowrap rounded px-2.5 py-1 font-medium transition-colors ${
                    inspectorTab === 'history'
                      ? 'bg-zinc-800 text-zinc-100'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  History{historyQuery.data ? ` (${historyQuery.data.total})` : ''}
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

            {inspectorTab === 'history' ? (
              <div className="flex min-h-0 flex-1 flex-col">
                <div className="flex items-center justify-between border-b border-zinc-800/70 px-3 py-2 text-[11px]">
                  <span className="text-zinc-400">
                    Recent queries (click to restore)
                  </span>
                  {(historyQuery.data?.total ?? 0) > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        void clearSearchHistory().then(() =>
                          historyQuery.refetch(),
                        );
                      }}
                      className="text-rose-400 hover:underline"
                    >
                      Clear all
                    </button>
                  )}
                </div>
                <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
                  {(historyQuery.data?.entries ?? []).length === 0 ? (
                    <div className="rounded border border-dashed border-zinc-800 p-4 text-center text-xs text-zinc-500">
                      No search history yet. Run a query to log it here.
                    </div>
                  ) : (
                    (historyQuery.data?.entries ?? []).map((entry) => (
                      <div
                        key={entry.entry_id}
                        onMouseEnter={(e) => {
                          const rect = e.currentTarget.getBoundingClientRect();
                          const popWidth = 264;
                          const left = Math.max(12, rect.left - popWidth - 10);
                          const top = Math.min(
                            Math.max(12, rect.top),
                            window.innerHeight - 230,
                          );
                          setHoveredHistory({ entry, top, left });
                        }}
                        onMouseLeave={() => setHoveredHistory(null)}
                        className="rounded-md border border-zinc-800 bg-zinc-950/60 p-2.5 text-xs transition-colors hover:border-zinc-700"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setHoveredHistory(null);
                              setTopK(entry.top_k);
                              setMinSimilarity(entry.min_similarity ?? 0);
                              replayMutation.mutate(entry.entry_id);
                            }}
                            className="min-w-0 flex-1 text-left"
                          >
                            <div className="truncate font-medium text-zinc-100">
                              {entry.query}
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                              <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 uppercase text-indigo-300">
                                {entry.search_mode}
                              </span>
                              {entry.generated_answer && (
                                <span className="rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 uppercase text-emerald-300">
                                  RAG
                                </span>
                              )}
                              <span>{entry.collection_name}</span>
                              <span>
                                {entry.result_count} hits
                                {entry.top_score !== null
                                  ? ` · top ${entry.top_score.toFixed(3)}`
                                  : ''}
                              </span>
                            </div>
                          </button>
                          <button
                            type="button"
                            title="Delete entry"
                            onClick={() => {
                              void deleteSearchHistoryEntry(entry.entry_id).then(
                                () => historyQuery.refetch(),
                              );
                            }}
                            className="shrink-0 rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            ) : inspectorTab === 'rankings' ? (
              !searchResult ? (
                <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-xs text-zinc-500">
                  <p className="text-zinc-400">Run a query to inspect nearest chunks.</p>
                  <p className="mt-1">
                    The query will be projected into the existing space and its Top K matches will highlight.
                  </p>
                </div>
              ) : filteredResults.length === 0 ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-1.5 p-6 text-center text-xs text-zinc-400">
                  <p className="font-medium text-zinc-300">
                    No relevant chunks found.
                  </p>
                  {minSimilarity > 0 ? (
                    <p className="max-w-xs text-[11px] text-zinc-500">
                      No vectors met the minimum similarity threshold (≥{minSimilarity.toFixed(2)}). Try lowering the <strong className="text-zinc-300">Min sim</strong> slider or rephrasing your question.
                    </p>
                  ) : (
                    <p className="text-[11px] text-zinc-500">
                      No matching vectors found.
                    </p>
                  )}
                </div>
              ) : (
                <div className="flex min-h-0 flex-1 flex-col">
                  <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
                    {filteredResults.map((item) => {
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
            ) : isStreaming ? (
              <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4 text-xs">
                <div className="space-y-1.5 rounded-md border border-zinc-800 bg-zinc-950/80 p-3 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-zinc-300">
                    <span className="inline-flex items-center gap-1.5">
                      <Loader2 className="h-3 w-3 animate-spin text-emerald-400" />
                      {streamMessage || `Generating with ${activeLlmModel}...`}
                    </span>
                    <span className="text-zinc-500">
                      {(streamElapsedMs / 1000).toFixed(1)}s
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 pt-1 text-[10px]">
                    <span
                      className={
                        streamStage === 'context'
                          ? 'text-emerald-300'
                          : 'text-emerald-500'
                      }
                    >
                      {streamStage === 'context' ? '●' : '✓'} Context
                    </span>
                    <span
                      className={
                        streamStage === 'model'
                          ? 'text-amber-300'
                          : streamStage === 'generating'
                            ? 'text-emerald-500'
                            : 'text-zinc-600'
                      }
                    >
                      {streamStage === 'model'
                        ? '●'
                        : streamStage === 'generating'
                          ? '✓'
                          : '○'}{' '}
                      Model load / prompt
                    </span>
                    <span
                      className={
                        streamStage === 'generating'
                          ? 'text-emerald-300'
                          : 'text-zinc-600'
                      }
                    >
                      {streamStage === 'generating' ? '●' : '○'} Streaming tokens
                    </span>
                  </div>
                </div>

                {streamText ? (
                  <div className="whitespace-pre-wrap rounded-lg border border-zinc-800 bg-zinc-950/75 p-3.5 text-xs leading-relaxed text-zinc-100">
                    {streamText}
                    <span className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-emerald-400 align-middle" />
                  </div>
                ) : (
                  <div className="rounded-lg border border-dashed border-zinc-800 p-4 text-center text-[11px] text-zinc-500">
                    Waiting for first token from {activeLlmModel}...
                  </div>
                )}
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
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-zinc-400">
                    <span>Model: {ragResult.llm_model}</span>
                    <span>
                      Cited: {ragResult.cited_indices.length} / {ragResult.citations.length} chunks
                    </span>
                  </div>
                  {streamStats && (
                    <div className="flex flex-wrap items-center gap-2 rounded border border-zinc-800/80 bg-zinc-950/70 px-2.5 py-1 font-mono text-[10px] text-zinc-400">
                      {streamStats.ttft_ms != null && (
                        <span className="text-amber-300">
                          TTFT{' '}
                          {streamStats.ttft_ms >= 1000
                            ? `${(streamStats.ttft_ms / 1000).toFixed(1)}s`
                            : `${streamStats.ttft_ms}ms`}
                        </span>
                      )}
                      {streamStats.eval_count != null && (
                        <span>· {streamStats.eval_count} tokens</span>
                      )}
                      {streamStats.tokens_per_second != null && (
                        <span className="text-emerald-300">
                          · {streamStats.tokens_per_second.toFixed(1)} tok/s
                        </span>
                      )}
                      {(streamStats.total_duration_ms != null ||
                        streamElapsedMs > 0) && (
                        <span>
                          ·{' '}
                          {(
                            (streamStats.total_duration_ms ?? streamElapsedMs) /
                            1000
                          ).toFixed(1)}
                          s total
                        </span>
                      )}
                    </div>
                  )}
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

      {hoveredHistory && (() => {
        const e = hoveredHistory.entry;
        const m = e.generated_answer?.metrics;
        const fmtMs = (ms: number | null | undefined) =>
          ms == null ? '—' : ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
        return (
          <div
            style={{ top: hoveredHistory.top, left: hoveredHistory.left }}
            className="pointer-events-none fixed z-50 w-[264px] space-y-2 rounded-lg border border-zinc-700 bg-zinc-950/95 p-3 text-[11px] shadow-2xl backdrop-blur"
          >
            <div className="space-y-1 border-b border-zinc-800 pb-2">
              <div className="font-mono text-[10px] uppercase tracking-wider text-indigo-300">
                Retrieval Metrics
              </div>
              <div className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[10px]">
                <span className="text-zinc-500">Mode</span>
                <span className="text-right text-zinc-200 uppercase">
                  {e.search_mode}
                  {e.search_mode === 'hybrid' ? ` (α=${e.hybrid_alpha.toFixed(1)})` : ''}
                </span>
                <span className="text-zinc-500">Top / Avg</span>
                <span className="text-right text-zinc-200">
                  {e.top_score != null ? e.top_score.toFixed(3) : '—'} /{' '}
                  {e.avg_score != null ? e.avg_score.toFixed(3) : '—'}
                </span>
                <span className="text-zinc-500">Top-K / Min</span>
                <span className="text-right text-zinc-200">
                  {e.top_k} / {e.min_similarity != null ? `≥${e.min_similarity.toFixed(2)}` : 'off'}
                </span>
                <span className="text-zinc-500">Projection</span>
                <span className="text-right text-zinc-200 uppercase">
                  {e.algorithm} · {e.dimensions}D
                </span>
              </div>
            </div>

            {e.generated_answer ? (
              <div className="space-y-1">
                <div className="flex items-center justify-between font-mono text-[10px]">
                  <span className="uppercase tracking-wider text-emerald-300">
                    RAG Metrics
                  </span>
                  <span className="truncate pl-2 text-zinc-400">
                    {e.generated_answer.llm_model}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[10px]">
                  <span className="text-zinc-500">TTFT</span>
                  <span className="text-right text-amber-300">
                    {fmtMs(m?.ttft_ms)}
                  </span>
                  <span className="text-zinc-500">Total time</span>
                  <span className="text-right text-zinc-200">
                    {fmtMs(m?.total_duration_ms)}
                  </span>
                  <span className="text-zinc-500">Speed</span>
                  <span className="text-right text-emerald-300">
                    {m?.tokens_per_second != null
                      ? `${m.tokens_per_second.toFixed(1)} tok/s`
                      : '—'}
                  </span>
                  <span className="text-zinc-500">Tokens</span>
                  <span className="text-right text-zinc-200">
                    {m?.eval_count != null ? `${m.eval_count} out` : '—'}
                    {m?.prompt_eval_count != null ? ` · ${m.prompt_eval_count} in` : ''}
                  </span>
                  <span className="text-zinc-500">Citations</span>
                  <span className="text-right text-zinc-200">
                    {e.generated_answer.cited_indices.length} /{' '}
                    {e.generated_answer.citations.length} cited
                  </span>
                </div>
              </div>
            ) : (
              <div className="font-mono text-[10px] text-zinc-500">
                No RAG answer generated for this run.
              </div>
            )}
          </div>
        );
      })()}
    </div>
  );
}
