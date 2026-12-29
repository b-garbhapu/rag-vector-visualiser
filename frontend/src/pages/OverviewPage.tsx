import { RefreshCw } from 'lucide-react';
import { ArchitectureDiagram } from '../components/ArchitectureDiagram';
import type { HealthResponse, OllamaStatusResponse } from '../types/api';

interface OverviewPageProps {
  health?: HealthResponse;
  healthLoading: boolean;
  healthError: Error | null;
  ollama?: OllamaStatusResponse;
  ollamaLoading: boolean;
  documentCount: number;
  totalChunkCount: number;
  collectionCount: number;
  totalVectorCount: number;
  onRefresh: () => void;
}

interface StatCardProps {
  label: string;
  value: string;
  hint: string;
}

function StatCard({ label, value, hint }: StatCardProps) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-4">
      <div className="text-xs font-medium uppercase tracking-wider text-zinc-500">
        {label}
      </div>
      <div className="mt-2 font-mono text-2xl font-semibold text-zinc-100">
        {value}
      </div>
      <div className="mt-1 text-xs text-zinc-400">{hint}</div>
    </div>
  );
}

export function OverviewPage({
  health,
  healthLoading,
  healthError,
  ollama,
  ollamaLoading,
  documentCount,
  totalChunkCount,
  collectionCount,
  totalVectorCount,
  onRefresh,
}: OverviewPageProps) {
  const backendStatus = healthLoading
    ? 'Checking...'
    : healthError
      ? 'Offline'
      : health?.status === 'ok'
        ? `Online (v${health.version})`
        : 'Unknown';

  const ollamaStatus = ollamaLoading
    ? 'Checking...'
    : ollama?.connected
      ? `Connected (${ollama.model_count} models)`
      : 'Not connected';

  return (
    <div className="space-y-8">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
            System Overview
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Local-first RAG experimentation and vector-space visualiser.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-2 rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh status
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="Backend API"
          value={backendStatus}
          hint={healthError ? healthError.message : 'FastAPI on localhost:8000'}
        />
        <div
          tabIndex={0}
          className="group relative rounded-lg border border-zinc-800 bg-zinc-900/50 p-4 outline-none transition-colors hover:border-indigo-500/50 focus-visible:border-indigo-500/60"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-medium uppercase tracking-wider text-zinc-500">
              Ollama
            </div>
            <span className="text-[10px] text-zinc-500 transition-colors group-hover:text-indigo-400">
              hover for models
            </span>
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold text-zinc-100">
            {ollamaStatus}
          </div>
          <div className="mt-1 text-xs text-zinc-400">
            {ollama?.base_url ?? 'http://localhost:11434'}
          </div>

          <div className="pointer-events-none invisible absolute left-0 right-0 top-full z-30 mt-2 origin-top scale-95 rounded-lg border border-zinc-700 bg-zinc-950/95 p-3.5 opacity-0 shadow-2xl shadow-black/60 backdrop-blur transition-all duration-150 group-hover:pointer-events-auto group-hover:visible group-hover:scale-100 group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:visible group-focus-within:scale-100 group-focus-within:opacity-100 sm:right-auto sm:w-80">
            <div className="text-xs font-medium text-zinc-200">
              Discovered Ollama Models
            </div>
            <p className="mt-0.5 text-[11px] text-zinc-400">
              Discovered dynamically from your local Ollama instance.
            </p>
            {ollamaLoading ? (
              <div className="mt-2.5 text-xs text-zinc-500">
                Querying Ollama...
              </div>
            ) : ollama?.connected && ollama.models.length > 0 ? (
              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {ollama.models.map((modelName) => (
                  <span
                    key={modelName}
                    className="rounded border border-zinc-700/80 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-200"
                  >
                    {modelName}
                  </span>
                ))}
              </div>
            ) : (
              <div className="mt-2.5 rounded border border-zinc-800 bg-zinc-900/70 p-2 text-[11px] text-zinc-400">
                {ollama?.connected
                  ? 'Ollama is running, but no models are pulled yet.'
                  : `Could not reach Ollama (${ollama?.error ?? 'not running'}).`}
              </div>
            )}
          </div>
        </div>
        <StatCard
          label="Indexed Documents"
          value={`${documentCount} (${totalChunkCount} chunks)`}
          hint="Markdown files ingested locally"
        />
        <StatCard
          label="Stored Vectors"
          value={`${totalVectorCount}`}
          hint={`${collectionCount} vector collection${collectionCount === 1 ? '' : 's'}`}
        />
      </div>

      <ArchitectureDiagram
        documentCount={documentCount}
        totalChunkCount={totalChunkCount}
        totalVectorCount={totalVectorCount}
        collectionCount={collectionCount}
        modelCount={ollama?.connected ? ollama.model_count : undefined}
      />
    </div>
  );
}
