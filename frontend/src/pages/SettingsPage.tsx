import { useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { CheckCircle2, FolderOpen, Loader2, Save, Settings } from 'lucide-react';
import { fetchConfig, updateConfig } from '../services/api';
import type { AppConfigResponse } from '../types/api';

function SettingsForm({ config }: { config: AppConfigResponse }) {
  const queryClient = useQueryClient();

  const [ollamaUrl, setOllamaUrl] = useState(config.ollama_base_url);
  const [maxFileMb, setMaxFileMb] = useState(config.max_file_size_mb);
  const [maxDocChars, setMaxDocChars] = useState(config.max_document_chars);
  const [maxChunks, setMaxChunks] = useState(config.max_chunks_per_document);
  const [minTokens, setMinTokens] = useState(config.min_chunk_tokens);
  const [maxTokens, setMaxTokens] = useState(config.max_chunk_tokens);
  const [overlap, setOverlap] = useState(config.chunk_overlap);
  const [savedToast, setSavedToast] = useState(false);

  const saveMutation = useMutation({
    mutationFn: updateConfig,
    onSuccess: (updated) => {
      queryClient.setQueryData(['config'], updated);
      void queryClient.invalidateQueries({ queryKey: ['ollama-status'] });
      void queryClient.invalidateQueries({ queryKey: ['embedding-models'] });
      setSavedToast(true);
    },
  });

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setSavedToast(false);
    saveMutation.mutate({
      ollama_base_url: ollamaUrl.trim(),
      max_file_size_mb: maxFileMb,
      max_document_chars: maxDocChars,
      max_chunks_per_document: maxChunks,
      min_chunk_tokens: minTokens,
      max_chunk_tokens: maxTokens,
      chunk_overlap: overlap,
    });
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <form
        onSubmit={handleSubmit}
        className="space-y-5 rounded-lg border border-zinc-800 bg-zinc-900/45 p-5 lg:col-span-7"
      >
        <div className="flex items-center gap-2 border-b border-zinc-800 pb-3">
          <Settings className="h-4 w-4 text-indigo-400" />
          <h2 className="text-sm font-medium text-zinc-100">
            Runtime Configuration
          </h2>
        </div>

        <div className="space-y-1.5">
          <label className="block text-xs text-zinc-400">
            Local Ollama Base URL
          </label>
          <input
            type="text"
            value={ollamaUrl}
            onChange={(e) => setOllamaUrl(e.target.value)}
            placeholder="http://localhost:11434"
            className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
          <p className="text-[11px] text-zinc-500">
            Endpoint used for model discovery, embeddings, and local RAG generation.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Max File Size (MB)
            </label>
            <input
              type="number"
              min={1}
              max={50}
              value={maxFileMb}
              onChange={(e) => setMaxFileMb(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Max Document Chars
            </label>
            <input
              type="number"
              min={1000}
              max={1000000}
              step={1000}
              value={maxDocChars}
              onChange={(e) => setMaxDocChars(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Max Chunks / Doc
            </label>
            <input
              type="number"
              min={10}
              max={5000}
              value={maxChunks}
              onChange={(e) => setMaxChunks(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Default Min Tokens
            </label>
            <input
              type="number"
              min={20}
              max={2000}
              value={minTokens}
              onChange={(e) => setMinTokens(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Default Max Tokens
            </label>
            <input
              type="number"
              min={50}
              max={4000}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
          <div className="space-y-1">
            <label className="block text-xs text-zinc-400">
              Default Overlap
            </label>
            <input
              type="number"
              min={0}
              max={1000}
              value={overlap}
              onChange={(e) => setOverlap(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-xs text-zinc-100"
            />
          </div>
        </div>

        {saveMutation.isError && (
          <div className="rounded border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
            {saveMutation.error.message}
          </div>
        )}

        {savedToast && (
          <div className="flex items-center gap-2 rounded border border-emerald-500/40 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
            Runtime configuration updated.
          </div>
        )}

        <button
          type="submit"
          disabled={saveMutation.isPending}
          className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-indigo-500 disabled:opacity-50"
        >
          {saveMutation.isPending ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Save className="h-3.5 w-3.5" />
          )}
          Save Configuration
        </button>
      </form>

      <div className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/45 p-5 lg:col-span-5">
        <div className="flex items-center gap-2 border-b border-zinc-800 pb-3">
          <FolderOpen className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-medium text-zinc-100">
            Environment &amp; Storage
          </h2>
        </div>

        <div className="space-y-2.5 text-xs">
          <div className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <span className="text-zinc-400">Application</span>
            <span className="font-mono text-zinc-200">
              {config.app_name} v{config.app_version}
            </span>
          </div>
          <div className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <span className="text-zinc-400">Vector Store</span>
            <span className="font-mono text-emerald-300">
              {config.vector_backend}
            </span>
          </div>
          <div className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <span className="text-zinc-400">Allowed Uploads</span>
            <span className="font-mono text-zinc-200">
              {config.allowed_extensions.map((ext) => `.${ext}`).join(', ')}
            </span>
          </div>
        </div>

        <div className="space-y-2 pt-2">
          <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
            Local Storage Directories
          </h3>
          <div className="space-y-1.5">
            {Object.entries(config.storage_paths).map(([key, path]) => (
              <div
                key={key}
                className="rounded border border-zinc-800/80 bg-zinc-950/70 p-2.5"
              >
                <div className="font-mono text-[10px] uppercase text-indigo-300">
                  {key}
                </div>
                <div className="mt-0.5 break-all font-mono text-[11px] text-zinc-400">
                  {path}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export function SettingsPage() {
  const configQuery = useQuery({
    queryKey: ['config'],
    queryFn: fetchConfig,
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-zinc-100">
          Settings
        </h1>
        <p className="mt-1 text-sm text-zinc-400">
          Inspect local storage paths and adjust runtime ingestion, chunking, and Ollama limits.
        </p>
      </div>

      {configQuery.isLoading ? (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-8 text-xs text-zinc-400">
          Loading configuration...
        </div>
      ) : configQuery.isError ? (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-4 text-xs text-rose-300">
          {configQuery.error.message}
        </div>
      ) : configQuery.data ? (
        <SettingsForm
          key={`${configQuery.data.ollama_base_url}-${configQuery.data.max_chunk_tokens}-${configQuery.data.max_file_size_mb}`}
          config={configQuery.data}
        />
      ) : null}
    </div>
  );
}
