/**
 * Shared alphaTex header helpers (title / capo directives).
 *
 * Extracted from ScoreViewer.tsx (v3.1) so App.tsx can reuse the exact same
 * battle-tested upsert semantics when applying piano-roll regenerated tex:
 * `\title` / `\capo` are frontend-level directives the converter does not
 * emit, and they must survive regeneration.
 */

const TITLE_MAX_LEN = 100;

/** Extract the score title from an alphaTex `\title "..."` header. */
export function extractTexTitle(tex: string): string | null {
  const match = tex.match(/^\\title\s+"([^"\r\n]*)"/m);
  const value = match?.[1]?.trim();
  return value ? value : null;
}

/**
 * Sanitize a user-typed score title exactly like the backend's
 * `sanitize_title`: strip control characters, neutralize `\` and `"` (the
 * validator's title regex `^"([^"]*)"$` allows no escaped quotes), collapse
 * whitespace, truncate, and fall back to "Untitled".
 */
export function sanitizeScoreTitle(raw: string): string {
  const cleaned = raw
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .replace(/\\/g, ' ')
    .replace(/"/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, TITLE_MAX_LEN);
  return cleaned.length > 0 ? cleaned : 'Untitled';
}

/**
 * Replace the first `\title "..."` directive in `tex` with `title`, or
 * insert one as the new first line when none exists (meta tag order is
 * free for both the deterministic validator and alphaTab's parser).
 * Defensive details: empty/whitespace-only `tex` is returned unchanged,
 * the replacement is produced by a replacer function so titles containing
 * `$` (`$&`, `$'`, `$$`) are never interpreted as JS regex replacement
 * patterns, and the match tolerates trailing spaces/CR so CRLF-formatted
 * sources round-trip cleanly.
 */
export function upsertTitleDirective(tex: string, title: string): string {
  if (!tex.trim()) return tex;
  const directive = `\\title "${title}"`;
  const existing = /^\\title\s+"[^"\r\n]*"[ \t]*\r?$/m;
  if (existing.test(tex)) {
    return tex.replace(existing, () => directive);
  }
  return `${directive}\n${tex}`;
}

// --- \capo directive ---------------------------------------------------------

export const CAPO_MAX = 12;

/**
 * One full `\capo N` header line. Group 1 captures the fret digits, group 2
 * the optional trailing CR, so CRLF-formatted sources round-trip cleanly.
 */
const CAPO_LINE_RE = /^\\capo[ \t]+(\d+)[ \t]*(\r?)$/m;

/**
 * Extract the capo fret from an alphaTex `\capo N` header (first match),
 * clamped to 0..12. Anything malformed reads as 0 (no capo).
 */
export function extractTexCapo(tex: string): number {
  const match = tex.match(CAPO_LINE_RE);
  const value = match ? Number(match[1]) : 0;
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(CAPO_MAX, Math.floor(value)));
}

/** The source's dominant line ending (CRLF when any CRLF pair exists). */
function detectLineEnding(tex: string): string {
  return tex.includes('\r\n') ? '\r\n' : '\n';
}

/**
 * Remove the `\capo` line together with its own trailing line break only —
 * the previous line's newline is never touched, and a `\capo` on the last
 * line without a trailing newline leaves no stray blank line.
 */
function removeCapoLine(tex: string): string {
  const match = tex.match(CAPO_LINE_RE);
  if (!match || match.index === undefined) return tex;
  let end = match.index + match[0].length;
  if (tex[end] === '\r') end += 1;
  if (tex[end] === '\n') end += 1;
  return tex.slice(0, match.index) + tex.slice(end);
}

/**
 * Upsert `\capo N` into the tex: an existing line is replaced via a replacer
 * function (so `$`-sequences in the tex are never interpreted as replacement
 * patterns) that re-appends the captured trailing CR so CRLF line endings
 * survive the replace, and capo 0 removes the directive entirely. A new
 * line is inserted with the source's dominant line ending right after the
 * `\title` line when present, else as the new first line.
 */
export function upsertCapoDirective(tex: string, capo: number): string {
  if (!tex.trim()) return tex;
  if (capo <= 0) return removeCapoLine(tex);
  const directive = `\\capo ${capo}`;
  if (CAPO_LINE_RE.test(tex)) {
    return tex.replace(
      CAPO_LINE_RE,
      (_full: string, _digits: string, cr: string) => directive + cr,
    );
  }
  const eol = detectLineEnding(tex);
  const titleMatch = tex.match(/^\\title\s+"[^"\r\n]*"[ \t]*\r?$/m);
  if (titleMatch && titleMatch.index !== undefined) {
    let end = titleMatch.index + titleMatch[0].length;
    if (tex[end] === '\r') end += 1;
    if (tex[end] === '\n') end += 1;
    return `${tex.slice(0, end)}${directive}${eol}${tex.slice(end)}`;
  }
  return `${directive}${eol}${tex}`;
}
