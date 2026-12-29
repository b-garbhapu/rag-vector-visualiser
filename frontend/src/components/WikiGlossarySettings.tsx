import { useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { BookOpen, Pencil, Plus, RotateCcw, Trash2, X } from 'lucide-react';
import {
  deleteWikiTerm,
  fetchWikiTerms,
  resetWikiTerms,
  upsertWikiTerm,
} from '../services/api';
import type { WikiCategory, WikiEntry } from '../types/api';

const CATEGORIES: WikiCategory[] = ['strategy', 'algorithm', 'concept', 'parameter'];

const CATEGORY_BADGE: Record<WikiCategory, string> = {
  strategy: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  algorithm: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  concept: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  parameter: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
};

export function WikiGlossarySettings() {
  const queryClient = useQueryClient();
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [termKey, setTermKey] = useState('');
  const [label, setLabel] = useState('');
  const [category, setCategory] = useState<WikiCategory>('concept');
  const [summary, setSummary] = useState('');
  const [tip, setTip] = useState('');
  const [aliasesText, setAliasesText] = useState('');
  const [filterText, setFilterText] = useState('');

  const wikiQuery = useQuery({
    queryKey: ['wiki-terms'],
    queryFn: fetchWikiTerms,
  });

  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ['wiki-terms'] });
  };

  const clearForm = () => {
    setEditingKey(null);
    setTermKey('');
    setLabel('');
    setCategory('concept');
    setSummary('');
    setTip('');
    setAliasesText('');
  };

  const upsertMutation = useMutation({
    mutationFn: (params: {
      key: string;
      label: string;
      category: WikiCategory;
      summary: string;
      tip: string;
      aliases: string[];
    }) =>
      upsertWikiTerm(params.key, {
        label: params.label,
        category: params.category,
        summary: params.summary,
        tip: params.tip,
        aliases: params.aliases,
      }),
    onSuccess: () => {
      clearForm();
      invalidate();
    },
  });

  const deleteMutation = useMutation({
    mutationFn: deleteWikiTerm,
    onSuccess: () => {
      invalidate();
    },
  });

  const resetMutation = useMutation({
    mutationFn: resetWikiTerms,
    onSuccess: () => {
      clearForm();
      invalidate();
    },
  });

  const startEdit = (entry: WikiEntry) => {
    setEditingKey(entry.key);
    setTermKey(entry.key);
    setLabel(entry.label);
    setCategory(entry.category);
    setSummary(entry.summary);
    setTip(entry.tip);
    setAliasesText(entry.aliases.join(', '));
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const resolvedKey = (editingKey ?? termKey) || label;
    if (!resolvedKey.trim() || !label.trim() || !summary.trim()) return;
    const aliases = aliasesText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    upsertMutation.mutate({
      key: resolvedKey.trim(),
      label: label.trim(),
      category,
      summary: summary.trim(),
      tip: tip.trim(),
      aliases,
    });
  };

  const allTerms = wikiQuery.data?.terms ?? [];
  const filteredTerms = allTerms.filter((t) => {
    const q = filterText.trim().toLowerCase();
    if (!q) return true;
    return (
      t.label.toLowerCase().includes(q) ||
      t.category.toLowerCase().includes(q) ||
      t.summary.toLowerCase().includes(q) ||
      t.aliases.some((a) => a.toLowerCase().includes(q))
    );
  });

  return (
    <section className="rounded-lg border border-zinc-800 bg-zinc-900/45 p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 pb-3">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-medium text-zinc-100">
            <BookOpen className="h-4 w-4 text-indigo-400" />
            Mini-Wiki Glossary ({allTerms.length})
          </h2>
          <p className="mt-1 text-xs text-zinc-400">
            Stored in <code className="font-mono text-zinc-300">storage/wiki_terms.json</code>. Terms are auto-matched inside the System Overview architecture blocks using their label, key, and aliases.
          </p>
        </div>

        <button
          type="button"
          onClick={() => resetMutation.mutate()}
          disabled={resetMutation.isPending}
          className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-[11px] font-medium text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
        >
          <RotateCcw className="h-3 w-3" />
          Reset defaults
        </button>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <form
          onSubmit={handleSubmit}
          className="space-y-3 rounded-md border border-zinc-800 bg-zinc-950/60 p-4 lg:col-span-5"
        >
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-medium text-zinc-200">
              {editingKey ? `Edit "${editingKey}"` : 'Add New Term'}
            </h3>
            {editingKey && (
              <button
                type="button"
                onClick={clearForm}
                className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-200"
              >
                <X className="h-3 w-3" />
                Cancel
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">
                Label
              </label>
              <input
                type="text"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
                placeholder="e.g. Cosine Similarity"
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-600"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">
                Category
              </label>
              <select
                value={category}
                onChange={(e) => setCategory(e.target.value as WikiCategory)}
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {!editingKey && (
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">
                Key (optional — auto-generated from label)
              </label>
              <input
                type="text"
                value={termKey}
                onChange={(e) => setTermKey(e.target.value)}
                placeholder="e.g. cosine_similarity"
                className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder:text-zinc-600"
              />
            </div>
          )}

          <div>
            <label className="mb-1 block text-[11px] text-zinc-400">
              Summary / Definition
            </label>
            <textarea
              rows={3}
              value={summary}
              onChange={(e) => setSummary(e.target.value)}
              placeholder="Plain-English explanation shown in the popover..."
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-600"
            />
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-zinc-400">
              Practical Tip (optional)
            </label>
            <input
              type="text"
              value={tip}
              onChange={(e) => setTip(e.target.value)}
              placeholder="When to use or what to watch out for..."
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-600"
            />
          </div>

          <div>
            <label className="mb-1 block text-[11px] text-zinc-400">
              Auto-match Aliases (comma-separated)
            </label>
            <input
              type="text"
              value={aliasesText}
              onChange={(e) => setAliasesText(e.target.value)}
              placeholder="e.g. cosine, cosine distance"
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder:text-zinc-600"
            />
          </div>

          {upsertMutation.isError && (
            <div className="rounded border border-rose-500/40 bg-rose-950/40 px-2.5 py-1.5 text-[11px] text-rose-300">
              {upsertMutation.error.message}
            </div>
          )}

          <button
            type="submit"
            disabled={!label.trim() || !summary.trim() || upsertMutation.isPending}
            className="inline-flex items-center gap-1.5 rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
            {editingKey ? 'Update Term' : 'Add Term'}
          </button>
        </form>

        <div className="space-y-2.5 lg:col-span-7">
          <input
            type="text"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter terms..."
            className="w-full rounded-md border border-zinc-800 bg-zinc-950/70 px-3 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-600"
          />

          <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
            {wikiQuery.isLoading ? (
              <div className="p-3 text-xs text-zinc-500">Loading glossary...</div>
            ) : wikiQuery.isError ? (
              <div className="rounded border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">
                Could not load glossary: {wikiQuery.error.message}. Restart the backend (<code className="font-mono">.\restart.ps1 --be</code>) if you just added this feature.
              </div>
            ) : filteredTerms.length === 0 ? (
              <div className="rounded border border-dashed border-zinc-800 p-4 text-xs text-zinc-500">
                No matching glossary terms.
              </div>
            ) : (
              filteredTerms.map((entry) => (
                <div
                  key={entry.key}
                  className="rounded-md border border-zinc-800/80 bg-zinc-950/50 p-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-medium text-zinc-100">
                        {entry.label}
                      </span>
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[9px] uppercase ${CATEGORY_BADGE[entry.category]}`}
                      >
                        {entry.category}
                      </span>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        title={`Edit ${entry.label}`}
                        onClick={() => startEdit(entry)}
                        className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-indigo-300"
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        title={`Delete ${entry.label}`}
                        onClick={() => deleteMutation.mutate(entry.key)}
                        className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-zinc-400">
                    {entry.summary}
                  </p>
                  {entry.aliases.length > 0 && (
                    <div className="mt-1.5 font-mono text-[10px] text-zinc-500">
                      aliases: {entry.aliases.join(', ')}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
