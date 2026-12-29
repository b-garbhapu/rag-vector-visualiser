import type { WikiEntry } from '../types/api';

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Automatically detect which Mini-Wiki glossary terms appear in a block's text.
 * Matches against each term's key, label, and optional aliases (case-insensitive).
 */
export function matchWikiTermsInText(
  text: string,
  terms: WikiEntry[],
): WikiEntry[] {
  if (!text.trim() || terms.length === 0) return [];

  const matched: WikiEntry[] = [];
  for (const term of terms) {
    const candidates = [term.label, term.key, ...(term.aliases ?? [])]
      .map((c) => c.trim())
      .filter((c) => c.length >= 2);

    const isMatch = candidates.some((candidate) => {
      const escaped = escapeRegExp(candidate);
      // Use non-alphanumeric boundaries so tokens like "hnsw:M", "utf-8", and "[N]" match cleanly
      const pattern = new RegExp(`(?:^|[^a-zA-Z0-9])${escaped}(?:$|[^a-zA-Z0-9])`, 'i');
      return pattern.test(text);
    });

    if (isMatch) {
      matched.push(term);
    }
  }
  return matched;
}
