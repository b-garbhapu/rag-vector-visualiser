import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Database,
  GitCompare,
  Loader2,
} from 'lucide-react';
import { VoiceInputButton } from '../components/VoiceInputButton';
import {
  compareExperiments,
  fetchProjection,
  listCollections,
  listEmbeddingModels,
} from '../services/api';
import type { ExperimentCompareResponse, SearchMode } from '../types/api';
import { partitionOllamaModels } from '../utils/models';

const SEARCH_MODES: Array<{ id: SearchMode; label: string }> = [
  { id: 'vector', label: 'Vector' },
  { id: 'bm25', label: 'BM25' },
  { id: 'hybrid', label: 'Hybrid' },
];

const MODE_BADGE_STYLE: Record<SearchMode, string> = {
  vector: 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300',
  bm25: 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300',
  hybrid: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
};

interface SelectedTarget {
  collectionName: string;
  searchMode: SearchMode;
}

function targetKey(collectionName: string, searchMode: SearchMode): string {
  return `${collectionName}::${searchMode}`;
}

const comparisonsStateCache: {
  selectedTargets: SelectedTarget[];
  compareQuery: string;
  compareTopK: number;
  compareMinSimilarity: number;
  hybridAlpha: number;
  generateAnswers: boolean;
  compareLlmModel: string;
  compareResult: ExperimentCompareResponse | null;
} = {
  selectedTargets: [],
  compareQuery: '',
  compareTopK: 5,
  compareMinSimilarity: 0,
  hybridAlpha: 0.7,
  generateAnswers: true,
  compareLlmModel: '',
  compareResult: null,
};

export function ExperimentsPage() {
  const [selectedTargets, setSelectedTargets] = useState<SelectedTarget[]>(
    comparisonsStateCache.selectedTargets,
  );
  const [expandedChunksCol, setExpandedChunksCol] = useState<string | null>(
    null,
  );
  const [compareQuery, setCompareQuery] = useState(
    comparisonsStateCache.compareQuery,
  );
  const [compareTopK, setCompareTopK] = useState(
    comparisonsStateCache.compareTopK,
  );
  const [compareMinSimilarity, setCompareMinSimilarity] = useState(
    comparisonsStateCache.compareMinSimilarity,
  );
  const [hybridAlpha, setHybridAlpha] = useState(
    comparisonsStateCache.hybridAlpha,
  );
  const [generateAnswers, setGenerateAnswers] = useState(
    comparisonsStateCache.generateAnswers,
  );
  const [compareLlmModel, setCompareLlmModel] = useState(
    comparisonsStateCache.compareLlmModel,
  );
  const [expandedContextIds, setExpandedContextIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] =
    useState<ExperimentCompareResponse | null>(
      comparisonsStateCache.compareResult,
    );

  useEffect(() => {
    comparisonsStateCache.selectedTargets = selectedTargets;
    comparisonsStateCache.compareQuery = compareQuery;
    comparisonsStateCache.compareTopK = compareTopK;
    comparisonsStateCache.compareMinSimilarity = compareMinSimilarity;
    comparisonsStateCache.hybridAlpha = hybridAlpha;
    comparisonsStateCache.generateAnswers = generateAnswers;
    comparisonsStateCache.compareLlmModel = compareLlmModel;
    comparisonsStateCache.compareResult = compareResult;
  }, [
    selectedTargets,
    compareQuery,
    compareTopK,
    compareMinSimilarity,
    hybridAlpha,
    generateAnswers,
    compareLlmModel,
    compareResult,
  ]);

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
  });

  const colChunksQuery = useQuery({
    queryKey: ['collection-chunks', expandedChunksCol],
    queryFn: () =>
      fetchProjection({
        collectionName: expandedChunksCol!,
        algorithm: 'pca',
        dimensions: 2,
      }),
    enabled: Boolean(expandedChunksCol),
  });

  const compareMutation = useMutation({
    mutationFn: compareExperiments,
    onSuccess: (data) => {
      setCompareResult(data);
    },
  });

  const collections = useMemo(
    () => collectionsQuery.data?.collections ?? [],
    [collectionsQuery.data?.collections],
  );
  const models = useMemo(
    () => modelsQuery.data?.models ?? [],
    [modelsQuery.data?.models],
  );
  const { completionModels, unclassifiedModels } = useMemo(
    () => partitionOllamaModels(models),
    [models],
  );
  const selectableLlmModels = useMemo(
    () => [...completionModels, ...unclassifiedModels],
    [completionModels, unclassifiedModels],
  );
  const activeLlmModel =
    compareLlmModel || selectableLlmModels[0]?.name || '';

  const hasHybridSelected = selectedTargets.some(
    (t) => t.searchMode === 'hybrid',
  );

  const selectedKeySet = useMemo(
    () =>
      new Set(
        selectedTargets.map((t) => targetKey(t.collectionName, t.searchMode)),
      ),
    [selectedTargets],
  );

  const toggleTarget = (collectionName: string, searchMode: SearchMode) => {
    const key = targetKey(collectionName, searchMode);
    setSelectedTargets((prev) => {
      if (prev.some((t) => targetKey(t.collectionName, t.searchMode) === key)) {
        return prev.filter(
          (t) => targetKey(t.collectionName, t.searchMode) !== key,
        );
      }
      if (prev.length >= 4) return prev;
      return [...prev, { collectionName, searchMode }];
    });
  };

  const handleCompare = (e: FormEvent) => {
    e.preventDefault();
    if (selectedTargets.length < 2 || !compareQuery.trim()) return;
    setExpandedContextIds([]);
    compareMutation.mutate({
      experimentIds: [],
      targets: selectedTargets.map((t) => ({
        collectionName: t.collectionName,
        searchMode: t.searchMode,
        hybridAlpha,
      })),
      query: compareQuery.trim(),
      topK: compareTopK,
      llmModel: generateAnswers && activeLlmModel ? activeLlmModel : undefined,
    });
  };

  const toggleContextExpanded = (id: string) => {
    setExpandedContextIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
          Comparisons
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Select 2–4 items across collections and search modes (Vector, BM25, Hybrid) to compare rankings, similarity scores, and grounded LLM answers side by side.
        </p>
      </div>

      {/* Vector Collections Picker */}
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/45 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-3">
          <h2 className="flex items-center gap-2 text-sm font-medium text-zinc-100">
            <Database className="h-4 w-4 text-emerald-400" />
            Vector Collections ({collections.length})
          </h2>
          <div className="flex items-center gap-3">
            {selectedTargets.length > 0 && (
              <button
                type="button"
                onClick={() => setSelectedTargets([])}
                className="text-[11px] text-indigo-400 hover:underline"
              >
                Clear ({selectedTargets.length})
              </button>
            )}
            <span className="font-mono text-[11px] text-zinc-400">
              Select 2–4 items ({selectedTargets.length}/4)
            </span>
          </div>
        </div>

        {collectionsQuery.isLoading ? (
          <div className="py-6 text-xs text-zinc-500">
            Loading collections...
          </div>
        ) : collections.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-10 text-center text-xs text-zinc-500">
            <Database className="mb-2 h-7 w-7 text-zinc-600" />
            <p className="text-zinc-300">No vector collections yet.</p>
            <p className="mt-1">
              Upload documents, create chunk sets, and embed them in{' '}
              <strong className="text-zinc-300">Models &amp; Embeddings</strong>{' '}
              to compare them here.
            </p>
          </div>
        ) : (
          <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {collections.map((col) => {
              const anySelected = SEARCH_MODES.some((m) =>
                selectedKeySet.has(targetKey(col.collection_name, m.id)),
              );
              const isChunksOpen = expandedChunksCol === col.collection_name;
              return (
                <div
                  key={`${col.vector_backend}:${col.collection_name}`}
                  className={`rounded-lg border p-3.5 transition-colors ${
                    anySelected
                      ? 'border-emerald-500/60 bg-emerald-950/15'
                      : 'border-zinc-800/90 bg-zinc-950/60'
                  }`}
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="truncate font-mono text-sm font-medium text-zinc-100">
                        {col.collection_name}
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${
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
                        <span className="rounded border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 text-emerald-300">
                          {col.embedding_model} ({col.dimensions}D)
                        </span>
                        <span className="rounded border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 text-zinc-400">
                          {col.vector_count} vectors · {col.document_ids.length}{' '}
                          doc{col.document_ids.length === 1 ? '' : 's'}
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setExpandedChunksCol((prev) =>
                          prev === col.collection_name
                            ? null
                            : col.collection_name,
                        )
                      }
                      className="inline-flex shrink-0 items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[10px] text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
                    >
                      {isChunksOpen ? 'Hide chunks' : 'View chunks'}
                      {isChunksOpen ? (
                        <ChevronUp className="h-3 w-3" />
                      ) : (
                        <ChevronDown className="h-3 w-3" />
                      )}
                    </button>
                  </div>

                  {/* Per-collection retrieval mode checkboxes (each counts toward max 4) */}
                  <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-zinc-800/70 pt-2.5">
                    <span className="mr-1 text-[10px] uppercase tracking-wider text-zinc-500">
                      Compare with:
                    </span>
                    {SEARCH_MODES.map((mode) => {
                      const checked = selectedKeySet.has(
                        targetKey(col.collection_name, mode.id),
                      );
                      const disabled = !checked && selectedTargets.length >= 4;
                      return (
                        <label
                          key={mode.id}
                          className={`inline-flex cursor-pointer items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                            checked
                              ? MODE_BADGE_STYLE[mode.id]
                              : disabled
                                ? 'cursor-not-allowed border-zinc-800/70 bg-zinc-950/40 text-zinc-600'
                                : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={disabled}
                            onChange={() =>
                              toggleTarget(col.collection_name, mode.id)
                            }
                            className="accent-indigo-500"
                          />
                          {mode.label}
                        </label>
                      );
                    })}
                  </div>

                  {isChunksOpen && (
                    <div className="mt-3 max-h-52 space-y-1.5 overflow-y-auto rounded-md border border-zinc-800 bg-zinc-950/80 p-2.5">
                      {colChunksQuery.isLoading ? (
                        <div className="p-2 text-[11px] text-zinc-500">
                          Loading chunks from {col.collection_name}...
                        </div>
                      ) : colChunksQuery.isError ? (
                        <div className="p-2 text-[11px] text-rose-300">
                          {colChunksQuery.error.message}
                        </div>
                      ) : (colChunksQuery.data?.points ?? []).length === 0 ? (
                        <div className="p-2 text-[11px] text-zinc-500">
                          No chunks stored in this collection.
                        </div>
                      ) : (
                        (colChunksQuery.data?.points ?? []).map((pt) => (
                          <div
                            key={pt.chunk_id}
                            className="rounded border border-zinc-800/80 bg-zinc-900/60 p-2 text-[11px]"
                          >
                            <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                              <span className="truncate text-indigo-300">
                                #{pt.chunk_index} {pt.heading || pt.filename}
                              </span>
                              <span className="shrink-0 text-zinc-500">
                                {pt.filename} · L{pt.start_line}–{pt.end_line}
                              </span>
                            </div>
                            <p className="mt-1 line-clamp-2 text-zinc-400">
                              {pt.text_preview}
                            </p>
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Side-by-Side Comparison Section */}
      <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/40 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <GitCompare className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-medium text-zinc-100">
              Side-by-Side Retrieval Comparison
            </h2>
          </div>
          <span className="text-xs text-zinc-400">
            Compare different collections, backends, or Vector / BM25 / Hybrid on the same query.
          </span>
        </div>

        <form
          onSubmit={handleCompare}
          className="flex flex-wrap items-center gap-2"
        >
          <input
            type="text"
            value={compareQuery}
            onChange={(e) => setCompareQuery(e.target.value)}
            placeholder="Enter a benchmark query to compare the selected items..."
            className="min-w-[240px] flex-1 rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-indigo-500 focus:outline-none"
          />
          <VoiceInputButton
            onTranscript={(text) => setCompareQuery(text)}
            className="h-[38px] w-[38px]"
          />
          <select
            value={compareTopK}
            onChange={(e) => setCompareTopK(Number(e.target.value))}
            aria-label="Comparison Top K"
            className="rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 font-mono text-xs text-zinc-200"
          >
            {[3, 5, 10].map((k) => (
              <option key={k} value={k}>
                Top {k}
              </option>
            ))}
          </select>

          {hasHybridSelected && (
            <label
              title="Hybrid blend weight between BM25 keyword (0.0) and Vector semantic (1.0)"
              className="flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 text-xs text-zinc-300"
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
                {Math.round(hybridAlpha * 100)}V/
                {Math.round((1 - hybridAlpha) * 100)}K
              </span>
            </label>
          )}

          <label
            title="Real-time minimum similarity filter across all compared items (0 = off)"
            className="flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 text-xs text-zinc-300"
          >
            <span className="whitespace-nowrap text-[11px] text-zinc-400">
              Min sim
            </span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={compareMinSimilarity}
              onChange={(e) => setCompareMinSimilarity(Number(e.target.value))}
              aria-label="Comparison minimum similarity threshold"
              className="w-20 accent-indigo-500"
            />
            <span className="w-10 text-right font-mono text-[11px] text-zinc-200">
              {compareMinSimilarity === 0
                ? 'off'
                : `≥${compareMinSimilarity.toFixed(2)}`}
            </span>
          </label>

          <label className="flex cursor-pointer items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={generateAnswers}
              onChange={(e) => setGenerateAnswers(e.target.checked)}
              className="accent-emerald-500"
            />
            <Bot className="h-3.5 w-3.5 text-emerald-400" />
            <span>Generate Answers</span>
          </label>

          {generateAnswers && (
            <select
              value={activeLlmModel}
              onChange={(e) => setCompareLlmModel(e.target.value)}
              disabled={selectableLlmModels.length === 0}
              aria-label="Comparison LLM model"
              className="max-w-48 rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 font-mono text-xs text-zinc-200 disabled:opacity-50"
            >
              {selectableLlmModels.length === 0 ? (
                <option value="">No LLM models</option>
              ) : (
                <>
                  {completionModels.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name}
                    </option>
                  ))}
                  {unclassifiedModels.length > 0 && (
                    <optgroup label="Unclassified">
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
          )}

          <button
            type="submit"
            disabled={
              selectedTargets.length < 2 ||
              !compareQuery.trim() ||
              (generateAnswers && !activeLlmModel) ||
              compareMutation.isPending
            }
            className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {compareMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <GitCompare className="h-3.5 w-3.5" />
            )}
            Compare ({selectedTargets.length})
          </button>
        </form>

        {compareMutation.isError && (
          <div className="rounded border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
            {compareMutation.error.message}
          </div>
        )}

        {compareResult && (() => {
          // Compute Top-K overlap across filtered result sets (using chunk_id, or filename+lines fallback)
          const itemSets = compareResult.entries.map((entry) => {
            const filtered = entry.results.filter(
              (hit) =>
                compareMinSimilarity === 0 ||
                hit.similarity_score >= compareMinSimilarity,
            );
            const label = `${entry.experiment.collection_name} [${(entry.search_mode ?? 'vector').toUpperCase()}]`;
            const idSet = new Set(
              filtered.map((h) => h.chunk_id || `${h.filename}:${h.start_line}-${h.end_line}`),
            );
            return { label, idSet };
          });

          const pairwiseOverlaps: Array<{
            pairLabel: string;
            shared: number;
            union: number;
            pct: number;
          }> = [];
          for (let i = 0; i < itemSets.length; i += 1) {
            for (let j = i + 1; j < itemSets.length; j += 1) {
              const a = itemSets[i];
              const b = itemSets[j];
              let shared = 0;
              a.idSet.forEach((id) => {
                if (b.idSet.has(id)) shared += 1;
              });
              const union = a.idSet.size + b.idSet.size - shared;
              const pct = union > 0 ? Math.round((shared / union) * 100) : 0;
              pairwiseOverlaps.push({
                pairLabel: `${a.label} vs ${b.label}`,
                shared,
                union,
                pct,
              });
            }
          }

          return (
          <div className="space-y-3">
            {pairwiseOverlaps.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 rounded-md border border-zinc-800 bg-zinc-950/60 px-3 py-2 text-[11px]">
                <span className="font-medium text-zinc-400">
                  Top-K Overlap (Jaccard):
                </span>
                {pairwiseOverlaps.map((ov) => (
                  <span
                    key={ov.pairLabel}
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                      ov.pct >= 80
                        ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                        : ov.pct >= 40
                          ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                          : 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                    }`}
                  >
                    {ov.pairLabel}: {ov.shared}/{ov.union} ({ov.pct}%)
                  </span>
                ))}
              </div>
            )}

          <div
            className={`grid grid-cols-1 gap-4 ${
              compareResult.entries.length === 2
                ? 'lg:grid-cols-2'
                : compareResult.entries.length === 3
                  ? 'lg:grid-cols-3'
                  : 'lg:grid-cols-2 xl:grid-cols-4'
            }`}
          >
            {compareResult.entries.map((entry) => {
              const filteredHits = entry.results.filter(
                (hit) =>
                  compareMinSimilarity === 0 ||
                  hit.similarity_score >= compareMinSimilarity,
              );
              const filteredScores = filteredHits.map(
                (hit) => hit.similarity_score,
              );
              const displayTop =
                filteredScores.length > 0 ? Math.max(...filteredScores) : null;
              const displayAvg =
                filteredScores.length > 0
                  ? filteredScores.reduce((a, b) => a + b, 0) /
                    filteredScores.length
                  : null;
              return (
                <div
                  key={entry.experiment.experiment_id}
                  className="flex flex-col rounded-lg border border-zinc-800 bg-zinc-950/70 p-4"
                >
                  <div className="border-b border-zinc-800 pb-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <div className="truncate font-mono text-sm font-semibold text-zinc-100">
                        {entry.experiment.collection_name}
                      </div>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase ${
                          MODE_BADGE_STYLE[entry.search_mode ?? 'vector']
                        }`}
                      >
                        {entry.search_mode ?? 'vector'}
                      </span>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                          entry.experiment.vector_backend === 'chroma'
                            ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                            : entry.experiment.vector_backend === 'qdrant'
                              ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                              : 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                        }`}
                      >
                        {entry.experiment.vector_backend === 'chroma'
                          ? 'chroma · HNSW'
                          : entry.experiment.vector_backend === 'qdrant'
                            ? 'qdrant local · exact'
                            : 'numpy · exact'}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-zinc-400">
                      {entry.experiment.chunking_strategy} ·{' '}
                      {entry.experiment.embedding_model} (
                      {entry.experiment.embedding_dimensions}D)
                    </div>
                    <div className="mt-2 flex flex-wrap items-center gap-3 font-mono text-[11px]">
                      <span className="text-emerald-300">
                        Top: {displayTop !== null ? displayTop.toFixed(3) : '—'}
                      </span>
                      <span className="text-indigo-300">
                        Avg: {displayAvg !== null ? displayAvg.toFixed(3) : '—'}
                      </span>
                      <span className="text-zinc-400">
                        {compareMinSimilarity > 0
                          ? `${filteredHits.length}/${entry.results.length} matched`
                          : `${entry.experiment.chunk_count} vectors`}
                      </span>
                    </div>
                  </div>

                  {entry.generated_answer && (
                    <div className="mt-3 space-y-2 rounded-md border border-emerald-500/30 bg-emerald-950/15 p-3">
                      <div className="flex items-center justify-between font-mono text-[10px] text-emerald-300">
                        <span className="inline-flex items-center gap-1.5 font-medium">
                          <Bot className="h-3 w-3" />
                          RAG Answer · {entry.generated_answer.llm_model}
                        </span>
                        <span>
                          Cited {entry.generated_answer.cited_indices.length}/
                          {entry.generated_answer.citations.length}
                        </span>
                      </div>
                      <div className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-100">
                        {entry.generated_answer.answer}
                      </div>
                      {entry.generated_answer.cited_indices.length > 0 && (
                        <div className="flex flex-wrap gap-1 pt-0.5">
                          {entry.generated_answer.cited_indices.map((idx) => (
                            <span
                              key={idx}
                              className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300"
                            >
                              [{idx}]
                            </span>
                          ))}
                        </div>
                      )}
                      <button
                        type="button"
                        onClick={() =>
                          toggleContextExpanded(entry.experiment.experiment_id)
                        }
                        className="flex w-full items-center justify-between border-t border-emerald-500/20 pt-2 text-[10px] text-zinc-400 hover:text-zinc-200"
                      >
                        <span>Inspect Context Used</span>
                        {expandedContextIds.includes(
                          entry.experiment.experiment_id,
                        ) ? (
                          <ChevronUp className="h-3 w-3" />
                        ) : (
                          <ChevronDown className="h-3 w-3" />
                        )}
                      </button>
                      {expandedContextIds.includes(
                        entry.experiment.experiment_id,
                      ) && (
                        <pre className="max-h-44 overflow-y-auto whitespace-pre-wrap rounded border border-zinc-800 bg-zinc-950 p-2 font-mono text-[10px] leading-relaxed text-zinc-400">
                          {entry.generated_answer.context_used}
                        </pre>
                      )}
                    </div>
                  )}

                  <div className="mt-3 space-y-2">
                    {filteredHits.length === 0 ? (
                      <div className="rounded-md border border-dashed border-zinc-800 p-4 text-center text-[11px] text-zinc-500">
                        No chunks ≥ {compareMinSimilarity.toFixed(2)} for this item.
                      </div>
                    ) : (
                      filteredHits.map((hit) => (
                        <div
                          key={hit.chunk_id}
                          className="rounded-md border border-zinc-800/80 bg-zinc-900/60 p-2.5 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-medium text-zinc-200">
                              #{hit.rank} {hit.heading || hit.filename}
                            </span>
                            <span className="shrink-0 font-mono text-[11px] text-emerald-300">
                              {hit.similarity_score.toFixed(3)}
                            </span>
                          </div>
                          <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
                            {hit.filename} · L{hit.start_line}–{hit.end_line}
                          </div>
                          <p className="mt-1.5 line-clamp-3 text-[11px] leading-relaxed text-zinc-400">
                            {hit.text_preview}
                          </p>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          </div>
          );
        })()}
      </div>
    </div>
  );
}
