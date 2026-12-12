import { RefreshCw } from 'lucide-react';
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
        <StatCard
          label="Ollama"
          value={ollamaStatus}
          hint={ollama?.base_url ?? 'http://localhost:11434'}
        />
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

      <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-5">
        <h2 className="text-sm font-medium text-zinc-200">
          Discovered Ollama Models
        </h2>
        <p className="mt-1 text-xs text-zinc-400">
          Models are discovered dynamically from your local Ollama instance.
        </p>

        {ollamaLoading ? (
          <div className="mt-4 text-xs text-zinc-500">Querying Ollama...</div>
        ) : ollama?.connected && ollama.models.length > 0 ? (
          <div className="mt-4 flex flex-wrap gap-2">
            {ollama.models.map((modelName) => (
              <span
                key={modelName}
                className="rounded-md border border-zinc-700/80 bg-zinc-800/70 px-2.5 py-1 font-mono text-xs text-zinc-200"
              >
                {modelName}
              </span>
            ))}
          </div>
        ) : (
          <div className="mt-4 rounded-md border border-zinc-800 bg-zinc-950/60 p-3 text-xs text-zinc-400">
            {ollama?.connected
              ? 'Ollama is running, but no models are pulled yet.'
              : `Could not reach Ollama (${ollama?.error ?? 'not running'}). Start Ollama locally and click Refresh status.`}
          </div>
        )}
      </div>
    </div>
  );
}
