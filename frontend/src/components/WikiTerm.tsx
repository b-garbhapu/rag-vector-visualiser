import { useEffect, useRef, useState } from 'react';
import { BookOpen, X } from 'lucide-react';
import type { WikiCategory, WikiEntry } from '../types/api';

const CATEGORY_STYLES: Record<WikiCategory, string> = {
  strategy: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  algorithm: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  concept: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  parameter: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
};

interface WikiTermProps {
  entry: WikiEntry;
}

export function WikiTerm({ entry }: WikiTermProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    if (!open) return;

    const handleOutsideClick = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };

    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  return (
    <span ref={containerRef} className="relative inline-block">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors ${
          open
            ? 'border-indigo-500/70 bg-indigo-500/20 text-indigo-100'
            : 'border-zinc-700/80 bg-zinc-900/80 text-zinc-200 underline decoration-dotted decoration-zinc-500 underline-offset-2 hover:border-indigo-500/50 hover:text-white'
        }`}
      >
        <BookOpen className="h-3 w-3 shrink-0 text-indigo-400" />
        <span>{entry.label}</span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label={entry.label}
          className="absolute bottom-full left-0 z-40 mb-2 w-72 rounded-lg border border-zinc-700 bg-zinc-950/95 p-3 shadow-2xl shadow-black/70 backdrop-blur"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-mono text-xs font-semibold text-zinc-100">
                {entry.label}
              </span>
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[9px] uppercase ${CATEGORY_STYLES[entry.category]}`}
              >
                {entry.category}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close definition"
              className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <p className="mt-2 text-[11px] leading-relaxed text-zinc-300">
            {entry.summary}
          </p>

          {entry.tip && (
            <div className="mt-2 rounded border border-zinc-800/80 bg-zinc-900/70 px-2 py-1.5 text-[10px] leading-relaxed text-zinc-400">
              <span className="font-medium text-indigo-300">Tip: </span>
              {entry.tip}
            </div>
          )}
        </div>
      )}
    </span>
  );
}
