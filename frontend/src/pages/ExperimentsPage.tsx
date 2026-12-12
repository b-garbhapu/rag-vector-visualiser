import { useMemo, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Bot,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  GitCompare,
  Loader2,
  Play,
  Trash2,
} from 'lucide-react';
import {
  compareExperiments,
  createExperiment,
  deleteExperiment,
  listDocuments,
  listEmbeddingModels,
  listExperiments,
} from '../services/api';
import type {
  ChunkingStrategy,
  ExperimentCompareResponse,
  ProjectionAlgorithm,
} from '../types/api';

const STRATEGIES: Array<{ value: ChunkingStrategy; label: string }> = [
  { value: 'markdown_recursive', label: 'Markdown Recursive' },
  { value: 'markdown_aware', label: 'Markdown Aware' },
  { value: 'fixed_size', label: 'Fixed Size' },
];

export function ExperimentsPage() {
  const queryClient = useQueryClient();

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [strategy, setStrategy] =
    useState<ChunkingStrategy>('markdown_recursive');
  const [minTokens, setMinTokens] = useState(100);
  const [maxTokens, setMaxTokens] = useState(800);
  const [overlap, setOverlap] = useState(120);
  const [embeddingModel, setEmbeddingModel] = useState('');
  const [projectionAlgorithm, setProjectionAlgorithm] =
    useState<ProjectionAlgorithm>('pca');
  const [topK, setTopK] = useState(5);

  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareQuery, setCompareQuery] = useState('');
  const [compareTopK, setCompareTopK] = useState(5);
  const [generateAnswers, setGenerateAnswers] = useState(true);
  const [compareLlmModel, setCompareLlmModel] = useState('');
  const [expandedContextIds, setExpandedContextIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] =
    useState<ExperimentCompareResponse | null>(null);

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  });

  const modelsQuery = useQuery({
    queryKey: ['embedding-models'],
    queryFn: listEmbeddingModels,
  });

  const experimentsQuery = useQuery({
    queryKey: ['experiments'],
    queryFn: listExperiments,
  });

  const createMutation = useMutation({
    mutationFn: createExperiment,
    onSuccess: (created) => {
      setName('');
      setDescription('');
      void queryClient.invalidateQueries({ queryKey: ['experiments'] });
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
      setCompareIds((prev) =>
        prev.length < 4 ? [...prev, created.experiment_id] : prev,
      );
    },
  });

  const deleteMutation = useMutation({
    mutationFn: deleteExperiment,
    onSuccess: (_data, deletedId) => {
      setCompareIds((prev) => prev.filter((id) => id !== deletedId));
      setCompareResult((prev) =>
        prev && prev.entries.some((e) => e.experiment.experiment_id === deletedId)
          ? null
          : prev,
      );
      void queryClient.invalidateQueries({ queryKey: ['experiments'] });
      void queryClient.invalidateQueries({ queryKey: ['collections'] });
    },
  });

  const compareMutation = useMutation({
    mutationFn: compareExperiments,
    onSuccess: (data) => {
      setCompareResult(data);
    },
  });

  const documents = docsQuery.data?.documents ?? [];
  const models = useMemo(
    () => modelsQuery.data?.models ?? [],
    [modelsQuery.data?.models],
  );
  const experiments = experimentsQuery.data?.experiments ?? [];
  const activeModel = embeddingModel || models[0]?.name || '';
  const defaultLlmModel = useMemo(() => {
    const nonEmbed = models.find(
      (m) => !m.name.toLowerCase().includes('embed'),
    );
    return nonEmbed?.name ?? models[0]?.name ?? '';
  }, [models]);
  const activeLlmModel = compareLlmModel || defaultLlmModel;

  const toggleDoc = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId)
        ? prev.filter((id) => id !== docId)
        : [...prev, docId],
    );
  };

  const toggleCompareId = (expId: string) => {
    setCompareIds((prev) => {
      if (prev.includes(expId)) {
        return prev.filter((id) => id !== expId);
      }
      if (prev.length >= 4) return prev;
      return [...prev, expId];
    });
  };

  const handleCreate = (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !activeModel) return;
    createMutation.mutate({
      name: name.trim(),
      description: description.trim(),
      documentIds: selectedDocIds.length > 0 ? selectedDocIds : undefined,
      chunkingStrategy: strategy,
      minTokens,
      maxTokens,
      overlap,
      embeddingModel: activeModel,
      projectionAlgorithm,
      topK,
    });
  };

  const handleCompare = (e: FormEvent) => {
    e.preventDefault();
    if (compareIds.length < 2 || !compareQuery.trim()) return;
    setExpandedContextIds([]);
    compareMutation.mutate({
      experimentIds: compareIds,
      query: compareQuery.trim(),
      topK: compareTopK,
      llmModel: generateAnswers && activeLlmModel ? activeLlmModel : undefined,
    });
  };

  const toggleContextExpanded = (expId: string) => {
    setExpandedContextIds((prev) =>
      prev.includes(expId)
        ? prev.filter((id) => id !== expId)
        : [...prev, expId],
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
          Experiments &amp; Comparisons
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Create isolated indexing experiments across chunking strategies and Ollama embedding models, then compare retrieval side by side.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Create Experiment Form */}
        <form
          onSubmit={handleCreate}
          className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/45 p-5 lg:col-span-5"
        >
          <div className="flex items-center gap-2 border-b border-zinc-800 pb-3">
            <FlaskConical className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-medium text-zinc-100">
              New Experiment
            </h2>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs text-zinc-400">
              Experiment Name
            </label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g., Recursive 500t · nomic-embed-text"
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs text-zinc-400">
              Notes (optional)
            </label>
            <input
              type="text"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Hypothesis or configuration notes"
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="block text-xs text-zinc-400">
                Chunking Strategy
              </label>
              <select
                value={strategy}
                onChange={(e) =>
                  setStrategy(e.target.value as ChunkingStrategy)
                }
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 text-xs text-zinc-200"
              >
                {STRATEGIES.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs text-zinc-400">
                Embedding Model
              </label>
              <select
                value={activeModel}
                onChange={(e) => setEmbeddingModel(e.target.value)}
                disabled={models.length === 0}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 font-mono text-xs text-zinc-200 disabled:opacity-50"
              >
                {models.length === 0 ? (
                  <option value="">No Ollama models</option>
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

          <div className="grid grid-cols-3 gap-2.5">
            <div className="space-y-1">
              <label className="block text-[11px] text-zinc-400">
                Min Tokens
              </label>
              <input
                type="number"
                min={20}
                max={2000}
                value={minTokens}
                onChange={(e) => setMinTokens(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-xs text-zinc-200"
              />
            </div>
            <div className="space-y-1">
              <label className="block text-[11px] text-zinc-400">
                Max Tokens
              </label>
              <input
                type="number"
                min={50}
                max={4000}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-xs text-zinc-200"
              />
            </div>
            <div className="space-y-1">
              <label className="block text-[11px] text-zinc-400">Overlap</label>
              <input
                type="number"
                min={0}
                max={1000}
                value={overlap}
                onChange={(e) => setOverlap(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-xs text-zinc-200"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label className="block text-[11px] text-zinc-400">
                Projection
              </label>
              <select
                value={projectionAlgorithm}
                onChange={(e) =>
                  setProjectionAlgorithm(e.target.value as ProjectionAlgorithm)
                }
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-xs uppercase text-zinc-200"
              >
                <option value="pca">PCA</option>
                <option value="umap">UMAP</option>
              </select>
            </div>
            <div className="space-y-1">
              <label className="block text-[11px] text-zinc-400">
                Default Top K
              </label>
              <input
                type="number"
                min={1}
                max={25}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-xs text-zinc-200"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-400">Source Documents</span>
              <span className="font-mono text-[11px] text-zinc-500">
                {selectedDocIds.length === 0
                  ? `All (${documents.length})`
                  : `${selectedDocIds.length} selected`}
              </span>
            </div>
            {documents.length === 0 ? (
              <div className="rounded border border-dashed border-zinc-800 p-3 text-xs text-zinc-500">
                Upload Markdown files in Documents first.
              </div>
            ) : (
              <div className="max-h-32 space-y-1 overflow-y-auto pr-1">
                {documents.map((doc) => (
                  <label
                    key={doc.document_id}
                    className="flex cursor-pointer items-center gap-2 rounded border border-zinc-800/80 bg-zinc-950/50 px-2.5 py-1.5 text-xs text-zinc-300 hover:border-zinc-700"
                  >
                    <input
                      type="checkbox"
                      checked={selectedDocIds.includes(doc.document_id)}
                      onChange={() => toggleDoc(doc.document_id)}
                      className="accent-indigo-500"
                    />
                    <span className="truncate">{doc.filename}</span>
                  </label>
                ))}
              </div>
            )}
          </div>

          {createMutation.isError && (
            <div className="rounded border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
              {createMutation.error.message}
            </div>
          )}

          <button
            type="submit"
            disabled={
              !name.trim() ||
              !activeModel ||
              documents.length === 0 ||
              createMutation.isPending
            }
            className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {createMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Create &amp; Index Experiment
          </button>
        </form>

        {/* Saved Experiments List */}
        <div className="flex flex-col rounded-lg border border-zinc-800 bg-zinc-900/45 p-5 lg:col-span-7">
          <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
            <h2 className="text-sm font-medium text-zinc-100">
              Saved Experiments ({experiments.length})
            </h2>
            <span className="font-mono text-[11px] text-zinc-400">
              Select 2–4 to compare ({compareIds.length}/4)
            </span>
          </div>

          {experiments.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center text-xs text-zinc-500">
              <FlaskConical className="mb-2 h-7 w-7 text-zinc-600" />
              <p className="text-zinc-300">No experiments created yet.</p>
              <p className="mt-1">
                Create two experiments with different chunking strategies or embedding models to compare retrieval quality.
              </p>
            </div>
          ) : (
            <div className="mt-3 max-h-[28rem] space-y-2.5 overflow-y-auto pr-1">
              {experiments.map((exp) => {
                const isChecked = compareIds.includes(exp.experiment_id);
                return (
                  <div
                    key={exp.experiment_id}
                    className={`rounded-lg border p-3.5 transition-colors ${
                      isChecked
                        ? 'border-indigo-500/60 bg-indigo-950/25'
                        : 'border-zinc-800/90 bg-zinc-950/60'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <label className="flex min-w-0 cursor-pointer items-start gap-2.5">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleCompareId(exp.experiment_id)}
                          className="mt-0.5 accent-indigo-500"
                        />
                        <div className="min-w-0">
                          <div className="truncate text-sm font-medium text-zinc-100">
                            {exp.name}
                          </div>
                          {exp.description && (
                            <p className="mt-0.5 text-xs text-zinc-400">
                              {exp.description}
                            </p>
                          )}
                        </div>
                      </label>

                      <button
                        type="button"
                        onClick={() => deleteMutation.mutate(exp.experiment_id)}
                        disabled={deleteMutation.isPending}
                        aria-label={`Delete ${exp.name}`}
                        className="rounded p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                      <span className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-indigo-300">
                        {exp.chunking_strategy}
                      </span>
                      <span className="rounded border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 text-zinc-300">
                        {exp.min_tokens}–{exp.max_tokens}t / ovl {exp.overlap}
                      </span>
                      <span className="rounded border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 text-emerald-300">
                        {exp.embedding_model} ({exp.embedding_dimensions}D)
                      </span>
                      <span className="rounded border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 text-zinc-400">
                        {exp.chunk_count} chunks · {exp.filenames.length} docs
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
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
            Each experiment embeds and searches strictly within its own vector space.
          </span>
        </div>

        <form onSubmit={handleCompare} className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={compareQuery}
            onChange={(e) => setCompareQuery(e.target.value)}
            placeholder="Enter a benchmark query to compare the selected experiments..."
            className="min-w-[240px] flex-1 rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-indigo-500 focus:outline-none"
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
              disabled={models.length === 0}
              aria-label="Comparison LLM model"
              className="max-w-48 rounded-md border border-zinc-700 bg-zinc-950/70 px-2.5 py-2 font-mono text-xs text-zinc-200 disabled:opacity-50"
            >
              {models.length === 0 ? (
                <option value="">No Ollama models</option>
              ) : (
                models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name}
                  </option>
                ))
              )}
            </select>
          )}

          <button
            type="submit"
            disabled={
              compareIds.length < 2 ||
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
            Compare ({compareIds.length})
          </button>
        </form>

        {compareMutation.isError && (
          <div className="rounded border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
            {compareMutation.error.message}
          </div>
        )}

        {compareResult && (
          <div
            className={`grid grid-cols-1 gap-4 ${
              compareResult.entries.length === 2
                ? 'lg:grid-cols-2'
                : compareResult.entries.length === 3
                  ? 'lg:grid-cols-3'
                  : 'lg:grid-cols-2 xl:grid-cols-4'
            }`}
          >
            {compareResult.entries.map((entry) => (
              <div
                key={entry.experiment.experiment_id}
                className="flex flex-col rounded-lg border border-zinc-800 bg-zinc-950/70 p-4"
              >
                <div className="border-b border-zinc-800 pb-3">
                  <div className="truncate text-sm font-semibold text-zinc-100">
                    {entry.experiment.name}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-zinc-400">
                    {entry.experiment.chunking_strategy} ·{' '}
                    {entry.experiment.embedding_model} (
                    {entry.experiment.embedding_dimensions}D)
                  </div>
                  <div className="mt-2 flex items-center gap-3 font-mono text-[11px]">
                    <span className="text-emerald-300">
                      Top:{' '}
                      {entry.top_score !== null
                        ? entry.top_score.toFixed(3)
                        : '—'}
                    </span>
                    <span className="text-indigo-300">
                      Avg:{' '}
                      {entry.avg_score !== null
                        ? entry.avg_score.toFixed(3)
                        : '—'}
                    </span>
                    <span className="text-zinc-400">
                      {entry.experiment.chunk_count} chunks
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
                  {entry.results.map((hit) => (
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
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
