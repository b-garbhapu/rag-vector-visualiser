import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { RefreshCw, ScatterChart, X } from 'lucide-react';
import { DocShapeIcon } from '../components/DocShapeIcon';
import { VectorPlot } from '../components/VectorPlot';
import { PLOT_PALETTE } from '../constants/palette';
import {
  fetchProjection,
  fetchVectorChunkDetail,
  listCollections,
} from '../services/api';
import type { ProjectionAlgorithm, VectorColorBy } from '../types/api';

const COLOR_BY_OPTIONS: Array<{ value: VectorColorBy; label: string }> = [
  { value: 'document', label: 'Doc' },
  { value: 'cluster', label: 'Cluster' },
  { value: 'section', label: 'Section' },
];

export function VectorExplorerPage() {
  const [selectedCollection, setSelectedCollection] = useState<string>('');
  const [algorithm, setAlgorithm] = useState<ProjectionAlgorithm>('pca');
  const [dimensions, setDimensions] = useState<2 | 3>(2);
  const [hiddenDocIds, setHiddenDocIds] = useState<string[]>([]);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [showLabels, setShowLabels] = useState<boolean>(false);
  const [colorBy, setColorBy] = useState<VectorColorBy>('document');

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const collections = collectionsQuery.data?.collections ?? [];
  const activeCollection = collections.some(
    (c) => c.collection_name === selectedCollection,
  )
    ? selectedCollection
    : (collections[0]?.collection_name ?? '');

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

  const detailQuery = useQuery({
    queryKey: ['vector-detail', activeCollection, selectedChunkId],
    queryFn: () => fetchVectorChunkDetail(selectedChunkId!, activeCollection),
    enabled: Boolean(activeCollection && selectedChunkId),
  });

  const points = useMemo(
    () => projectionQuery.data?.points ?? [],
    [projectionQuery.data?.points],
  );
  const uniqueDocs = useMemo(
    () =>
      Array.from(
        new Map(points.map((p) => [p.document_id, p.filename])).entries(),
      ),
    [points],
  );
  const docColorMap = useMemo(() => {
    const map: Record<string, string> = {};
    uniqueDocs.forEach(([docId], idx) => {
      map[docId] = PLOT_PALETTE[idx % PLOT_PALETTE.length];
    });
    return map;
  }, [uniqueDocs]);
  const docShapeIndexMap = useMemo(() => {
    const map: Record<string, number> = {};
    uniqueDocs.forEach(([docId], idx) => {
      map[docId] = idx;
    });
    return map;
  }, [uniqueDocs]);
  const visiblePoints = useMemo(
    () => points.filter((p) => !hiddenDocIds.includes(p.document_id)),
    [points, hiddenDocIds],
  );
  const clusterSummary = useMemo(() => {
    const counts = new Map<number, number>();
    for (const pt of visiblePoints) {
      counts.set(pt.cluster_id, (counts.get(pt.cluster_id) ?? 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0] - b[0]);
  }, [visiblePoints]);

  useEffect(() => {
    if (!selectedChunkId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedChunkId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedChunkId]);

  const toggleDocVisibility = (docId: string) => {
    setHiddenDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  return (
    <div className="flex h-[calc(100vh-3rem)] flex-col gap-4 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
            Vector Explorer
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Explore chunk embeddings in 2D or 3D space and click any point to inspect its text.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={activeCollection}
            onChange={(e) => {
              setSelectedCollection(e.target.value);
              setSelectedChunkId(null);
              setHiddenDocIds([]);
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
            {(['pca', 'umap'] as const).map((alg) => (
              <button
                key={alg}
                type="button"
                onClick={() => setAlgorithm(alg)}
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
                onClick={() => setDimensions(dim)}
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

          <div className="inline-flex rounded-md border border-zinc-700 bg-zinc-900 p-0.5 text-xs">
            {COLOR_BY_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setColorBy(opt.value)}
                className={`rounded px-2.5 py-1 transition-colors ${
                  colorBy === opt.value
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {opt.label}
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

          <button
            type="button"
            disabled={!activeCollection || projectionQuery.isFetching}
            onClick={() => void projectionQuery.refetch()}
            className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {!activeCollection ? (
        <div className="flex flex-1 flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-zinc-900/30 p-12 text-center">
          <ScatterChart className="mx-auto h-8 w-8 text-zinc-600" />
          <p className="mt-3 text-sm text-zinc-300">No vector collections found yet.</p>
          <p className="mt-1 text-xs text-zinc-500">
            Upload Markdown files in Documents, then generate embeddings in Model Config.
          </p>
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col items-stretch gap-4 lg:flex-row">
          <div className="relative flex h-64 shrink-0 flex-col lg:h-full lg:w-72">
            <div className="flex h-full flex-col gap-3 rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                  Document Filter
                </h2>
                <span className="font-mono text-[11px] text-zinc-500">
                  {uniqueDocs.length} docs
                </span>
              </div>
              {uniqueDocs.length === 0 ? (
                <div className="text-xs text-zinc-500">No documents in collection.</div>
              ) : (
                <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
                  {uniqueDocs.map(([docId, filename], idx) => {
                    const visible = !hiddenDocIds.includes(docId);
                    const dotColor = PLOT_PALETTE[idx % PLOT_PALETTE.length];
                    return (
                      <label
                        key={docId}
                        className="flex cursor-pointer items-center gap-2 rounded-md border border-zinc-800/80 bg-zinc-950/50 px-2.5 py-2 text-xs text-zinc-200 hover:border-zinc-700"
                      >
                        <input
                          type="checkbox"
                          checked={visible}
                          onChange={() => toggleDocVisibility(docId)}
                          className="accent-indigo-500"
                        />
                        <DocShapeIcon
                          index={idx}
                          color={dotColor}
                          dimensions={dimensions}
                        />
                        <span className="truncate">{filename}</span>
                      </label>
                    );
                  })}
                </div>
              )}

              {colorBy === 'cluster' && clusterSummary.length > 0 && (
                <div className="shrink-0 space-y-1.5 border-t border-zinc-800 pt-3">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                    Semantic Clusters
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {clusterSummary.map(([clusterId, count]) => (
                      <span
                        key={clusterId}
                        className="inline-flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950/70 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
                      >
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{
                            backgroundColor:
                              PLOT_PALETTE[clusterId % PLOT_PALETTE.length],
                          }}
                        />
                        C{clusterId + 1} ({count})
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {projectionQuery.data && (
                <div className="shrink-0 space-y-1 border-t border-zinc-800 pt-3 font-mono text-[11px] text-zinc-400">
                  <div className="truncate">Model: {projectionQuery.data.embedding_model}</div>
                  <div>Original dims: {projectionQuery.data.original_dimensions}</div>
                  <div>Visible points: {visiblePoints.length}</div>
                </div>
              )}
            </div>

            {selectedChunkId && (
              <div className="absolute inset-0 z-10 flex flex-col gap-3 rounded-lg border border-indigo-500/40 bg-zinc-900/95 p-4 shadow-2xl backdrop-blur-sm">
                <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
                  <h2 className="text-xs font-medium uppercase tracking-wider text-indigo-300">
                    Selected Vector
                  </h2>
                  <button
                    type="button"
                    onClick={() => setSelectedChunkId(null)}
                    aria-label="Close selected vector"
                    className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>

                {detailQuery.isLoading ? (
                  <div className="text-xs text-zinc-500">Loading chunk details...</div>
                ) : detailQuery.isError ? (
                  <div className="text-xs text-rose-400">{detailQuery.error.message}</div>
                ) : detailQuery.data ? (
                  <div className="flex min-h-0 flex-1 flex-col gap-3 text-xs">
                    <div className="shrink-0 space-y-1 font-mono text-[11px] text-zinc-400">
                      <div className="font-sans text-xs font-semibold text-zinc-100">
                        {detailQuery.data.filename}
                      </div>
                      {detailQuery.data.heading && (
                        <div className="text-indigo-300">{detailQuery.data.heading}</div>
                      )}
                      <div>
                        Chunk #{detailQuery.data.chunk_index} · Lines{' '}
                        {detailQuery.data.start_line}–{detailQuery.data.end_line}
                      </div>
                      <div>
                        {detailQuery.data.embedding_model} ({detailQuery.data.original_dimensions}D)
                      </div>
                    </div>

                    <pre className="max-h-44 shrink-0 overflow-y-auto whitespace-pre-wrap rounded-md border border-zinc-800 bg-zinc-950/80 p-3 font-sans text-xs leading-relaxed text-zinc-200">
                      {detailQuery.data.text}
                    </pre>

                    <div className="flex min-h-0 flex-1 flex-col gap-1.5 border-t border-zinc-800 pt-2.5">
                      <div className="shrink-0 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                        Nearest Neighbours
                      </div>
                      {detailQuery.data.neighbors.length === 0 ? (
                        <div className="text-[11px] text-zinc-500">
                          No other chunks in collection.
                        </div>
                      ) : (
                        <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
                          {detailQuery.data.neighbors.map((n) => (
                            <button
                              key={n.chunk_id}
                              type="button"
                              onClick={() => setSelectedChunkId(n.chunk_id)}
                              className="w-full rounded border border-zinc-800 bg-zinc-950/70 p-2 text-left transition-colors hover:border-indigo-500/50"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="truncate font-medium text-zinc-200">
                                  {n.heading || n.filename}
                                </span>
                                <span className="shrink-0 font-mono text-[10px] text-emerald-300">
                                  {n.similarity_score.toFixed(3)}
                                </span>
                              </div>
                              <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500">
                                {n.filename} · #{n.chunk_index}
                              </div>
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                ) : null}
              </div>
            )}
          </div>

          <div className="h-full min-h-0 min-w-0 flex-1 rounded-lg border border-zinc-800/80 bg-zinc-950/90 p-2 shadow-inner">
            {projectionQuery.isLoading ? (
              <div className="flex h-full items-center justify-center text-xs text-zinc-500">
                Computing {algorithm.toUpperCase()} {dimensions}D projection...
              </div>
            ) : projectionQuery.isError ? (
              <div className="flex h-full items-center justify-center text-xs text-rose-400">
                {projectionQuery.error.message}
              </div>
            ) : (
              <VectorPlot
                points={visiblePoints}
                dimensions={dimensions}
                algorithm={algorithm}
                selectedChunkId={selectedChunkId}
                onSelectChunk={setSelectedChunkId}
                revisionKey={`${activeCollection}-${algorithm}`}
                showLabels={showLabels}
                docColorMap={docColorMap}
                docShapeIndexMap={docShapeIndexMap}
                colorBy={colorBy}
              />
            )}
          </div>
        </div>
      )}
    </div>
  );
}
