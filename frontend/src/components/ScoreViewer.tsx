import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import * as alphaTab from '@coderline/alphatab';

interface ScoreViewerProps {
  alphatex: string;
  title?: string;
  bpm?: number;
  timeSignature?: string;
  onReload?: () => void;
  loading?: boolean;
}

interface ViewToggles {
  notation: boolean;
  tab: boolean;
  jianpu: boolean;
}

const SPEED_OPTIONS = [0.5, 0.75, 1.0, 1.25] as const;

/**
 * Strip characters that Windows/Unix filesystems reject, tidy whitespace, and
 * fall back to a generic stem so the download always gets a safe filename.
 */
function sanitizeFilename(raw: string): string {
  const cleaned = raw
    .replace(/[\\/:*?"<>|]/g, ' ')
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/^[. ]+/, '');
  return cleaned.length > 0 ? cleaned : 'score';
}

/**
 * Extract the score title from an alphaTex `\title "..."` header (first
 * match, no escaped quotes per the project's sanitizer). Returns `null`
 * when the applied tex has no usable title.
 */
function extractTexTitle(tex: string): string | null {
  const match = tex.match(/^\\title\s+"([^"\r\n]*)"/m);
  const value = match?.[1]?.trim();
  return value ? value : null;
}

const TITLE_MAX_LEN = 100;

/**
 * Sanitize a user-typed score title exactly like the backend's
 * `sanitize_title`: strip control characters, neutralize `\` and `"` (the
 * validator's title regex `^"([^"]*)"$` allows no escaped quotes), collapse
 * whitespace, truncate, and fall back to "Untitled".
 */
function sanitizeScoreTitle(raw: string): string {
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
function upsertTitleDirective(tex: string, title: string): string {
  if (!tex.trim()) return tex;
  const directive = `\\title "${title}"`;
  const existing = /^\\title\s+"[^"\r\n]*"[ \t]*\r?$/m;
  if (existing.test(tex)) {
    return tex.replace(existing, () => directive);
  }
  return `${directive}\n${tex}`;
}

export function ScoreViewer({
  alphatex,
  title,
  bpm,
  timeSignature,
  onReload,
  loading = false,
}: ScoreViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const apiRef = useRef<alphaTab.AlphaTabApi | null>(null);

  const [playerReady, setPlayerReady] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [views, setViews] = useState<ViewToggles>({
    notation: true,
    tab: true,
    jianpu: false,
  });

  // --- Live alphaTex editor state -----------------------------------------
  // `appliedTex` is the last *successfully loaded* alphaTex and drives
  // Play/Stop/Download/Print; `draft` is the textarea content; a new
  // transcription that arrives while the editor holds unapplied edits is
  // parked in `pendingNewTex` instead of silently clobbering them.
  const [editorOpen, setEditorOpen] = useState(false);
  const [appliedTex, setAppliedTex] = useState('');
  const [draft, setDraft] = useState('');
  const [pendingNewTex, setPendingNewTex] = useState<string | null>(null);
  // Score Title input: no per-keystroke side effects; committed on Enter or
  // blur (Escape reverts to the applied title).
  const [titleInput, setTitleInput] = useState('');

  // Mirrors of the latest state for the once-registered alphaTab event
  // handlers and the prop-change effect (same pattern as viewsRef).
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const appliedTexRef = useRef(appliedTex);
  appliedTexRef.current = appliedTex;
  // The alphaTex most recently handed to `api.tex()` — set BEFORE the call
  // so the `[appliedTex]` effect skips a second load when `scoreLoaded`
  // commits a draft applied via the editor, and so a failed draft can be
  // identified (and never committed) in the error handler.
  const lastLoadedTexRef = useRef<string | null>(null);
  const prevPropTexRef = useRef<string | null>(null);
  // Set on Enter/Escape in the Score Title input so the blur that follows
  // does NOT re-run the commit/revert with stale (pre-state-flush) values —
  // each commit/cancel executes strictly once.
  const skipNextBlurCommitRef = useRef(false);

  const viewsRef = useRef<ViewToggles>(views);
  viewsRef.current = views;

  const applyViewToggles = (
    score: alphaTab.model.Score | null,
    toggles: ViewToggles,
  ) => {
    if (!score) return;
    for (const track of score.tracks) {
      for (const staff of track.staves) {
        staff.showStandardNotation = toggles.notation;
        staff.showTablature = toggles.tab;
        staff.showNumbered = toggles.jianpu;
      }
    }
  };

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;

    setPlayerReady(false);
    setIsPlaying(false);
    setRenderError(null);

    const api = new alphaTab.AlphaTabApi(element, {
      core: {
        engine: 'svg',
        fontDirectory: '/font/',
        useWorkers: true,
      },
      player: {
        enablePlayer: true,
        enableCursor: true,
        enableUserInteraction: true,
        soundFont: '/soundfont/sonivox.sf2',
      },
    });

    apiRef.current = api;

    api.playerReady.on(() => {
      setPlayerReady(true);
    });

    api.playerStateChanged.on((args) => {
      setIsPlaying(args.state === alphaTab.synth.PlayerState.Playing);
    });

    api.scoreLoaded.on((score) => {
      applyViewToggles(score, viewsRef.current);
      setRenderError(null);
      // Commit the tex that was just loaded (manual Apply or prop-driven
      // load) so appliedTex always reflects the *successfully* rendered
      // score. A parse failure never fires scoreLoaded, so a broken draft
      // can never be committed.
      const loadedTex = lastLoadedTexRef.current;
      if (loadedTex !== null && loadedTex !== appliedTexRef.current) {
        setAppliedTex(loadedTex);
      }
    });

    api.error.on((err) => {
      console.error('[alphaTab error]', err);
      setRenderError(err.message || 'Failed to render alphaTex score.');
      // alphaTab 1.9's tex() is synchronous: a parse failure fires this
      // event WITHOUT calling renderScore, so the previous score stays
      // rendered and playable. Drop the failed tex from the last-loaded
      // slot so a later load of appliedTex (e.g. Reset) always re-renders.
      if (lastLoadedTexRef.current !== appliedTexRef.current) {
        lastLoadedTexRef.current = appliedTexRef.current;
      }
    });

    return () => {
      apiRef.current = null;
      api.destroy();
    };
  }, []);

  // New alphaTex prop arriving from App (mock reload or a fresh
  // transcription). When the editor holds unapplied edits, park the new tex
  // in pendingNewTex and show a banner instead of clobbering the draft.
  useEffect(() => {
    if (prevPropTexRef.current === alphatex) return;
    prevPropTexRef.current = alphatex;
    if (!alphatex) {
      setAppliedTex('');
      setDraft('');
      setPendingNewTex(null);
      return;
    }
    if (draftRef.current !== appliedTexRef.current) {
      setPendingNewTex(alphatex);
      return;
    }
    setPendingNewTex(null);
    setDraft(alphatex);
    // The [appliedTex] effect below loads it into alphaTab exactly once.
    setAppliedTex(alphatex);
  }, [alphatex]);

  // Load appliedTex (the last *successfully* rendered tex) into alphaTab.
  // The lastLoadedTexRef guard prevents a second api.tex() call when
  // scoreLoaded commits a draft that the Apply button already loaded.
  useEffect(() => {
    const api = apiRef.current;
    if (!api || !appliedTex.trim()) return;
    if (lastLoadedTexRef.current === appliedTex) return;
    setRenderError(null);
    lastLoadedTexRef.current = appliedTex;
    api.tex(appliedTex);
  }, [appliedTex]);

  // Keep the Score Title input seeded from the applied tex (fallback: prop
  // title, then "Untitled"). Safe to re-run unconditionally: a committed
  // rename changes appliedTex to a tex whose extracted title equals the
  // committed value (no-op), and while a pendingNewTex is parked the
  // appliedTex never changes, so a half-typed input is never disturbed.
  useEffect(() => {
    setTitleInput(extractTexTitle(appliedTex) ?? title ?? 'Untitled');
  }, [appliedTex, title]);

  useEffect(() => {
    const api = apiRef.current;
    if (!api) return;
    api.playbackSpeed = playbackSpeed;
  }, [playbackSpeed]);

  useEffect(() => {
    const api = apiRef.current;
    if (!api || !api.score) return;
    applyViewToggles(api.score, views);
    api.render();
  }, [views]);

  const handleToggleView = (key: keyof ViewToggles) => {
    setViews((prev) => {
      const next = { ...prev, [key]: !prev[key] };
      if (!next.notation && !next.tab && !next.jianpu) {
        return prev;
      }
      return next;
    });
  };

  const handlePlayPause = () => {
    const api = apiRef.current;
    if (!api || !playerReady) return;
    api.playPause();
  };

  const handleStop = () => {
    const api = apiRef.current;
    if (!api || !playerReady) return;
    api.stop();
  };

  // --- Shared tex loading / live editor handlers -----------------------------

  /**
   * Load a tex into alphaTab now and reset the draft to it. Used by
   * "Reset to generated", the pending-score banner's "Load new score", and
   * the Score Title commit (clean-draft case). Sets lastLoadedTexRef before
   * api.tex() so the [appliedTex] effect never double-loads (even when
   * appliedTex already equals the tex and the effect would not re-run
   * anyway).
   */
  const applyTexNow = (tex: string) => {
    setDraft(tex);
    setPendingNewTex(null);
    const api = apiRef.current;
    if (api && tex.trim()) {
      api.stop();
      setRenderError(null);
      lastLoadedTexRef.current = tex;
      setAppliedTex(tex);
      api.tex(tex);
    } else {
      setAppliedTex(tex);
    }
  };

  const handleApplyDraft = () => {
    const api = apiRef.current;
    if (!api || !draft.trim() || draft === appliedTex) return;
    api.stop();
    setRenderError(null);
    // Mark this draft as loading so the [appliedTex] effect does NOT call
    // api.tex() a second time when the scoreLoaded handler commits it.
    lastLoadedTexRef.current = draft;
    api.tex(draft);
  };

  const handleResetToGenerated = () => {
    applyTexNow(alphatex);
  };

  const handleLoadNewScore = () => {
    if (pendingNewTex == null) return;
    applyTexNow(pendingNewTex);
  };

  const handleKeepMyEdits = () => {
    setPendingNewTex(null);
  };

  // --- Score Title (custom rename) ------------------------------------------

  /**
   * Commit the Score Title input (Enter / blur): sanitize the raw input
   * exactly like the backend's `sanitize_title`, then upsert the
   * `\title "..."` directive into the BASE tex (the dirty draft when the
   * editor holds unapplied edits, else appliedTex). With a clean draft the
   * retitled tex is applied immediately through the guarded single-load
   * pipeline (one `api.tex()` call — the rendered header, Print/PDF, and
   * both download filenames pick up the new title automatically). With
   * unapplied editor edits the rename is only staged into the draft so the
   * user's edits are never clobbered or auto-committed.
   */
  const commitScoreTitle = () => {
    const clean = sanitizeScoreTitle(titleInput);
    setTitleInput(clean);
    const baseTex = draft !== appliedTex ? draft : appliedTex;
    if (!baseTex.trim()) return; // nothing loaded/staged to retitle yet
    // Compare against the BASE tex (the dirty draft when edits are staged)
    // so reverting a title while the draft is dirty still updates the
    // draft properly — and so an unchanged title is a strict no-op.
    if (clean === extractTexTitle(baseTex)) return;
    const newTex = upsertTitleDirective(baseTex, clean);
    if (draft !== appliedTex) {
      // Stage the rename into the dirty draft; it is applied together with
      // the user's edits via the Apply button.
      setDraft(newTex);
      return;
    }
    applyTexNow(newTex);
  };

  const handleTitleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      // The blur below fires synchronously BEFORE React flushes the
      // commit's state updates; mark it to be skipped so the commit runs
      // exactly once (a second, stale-closure call would trigger a
      // redundant api.tex() reload).
      skipNextBlurCommitRef.current = true;
      commitScoreTitle();
      event.currentTarget.blur();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      // Revert to the applied title, then skip the blur commit so the
      // pre-revert typed value is never re-committed from the stale
      // closure.
      skipNextBlurCommitRef.current = true;
      setTitleInput(extractTexTitle(appliedTex) ?? title ?? 'Untitled');
      event.currentTarget.blur();
    }
  };

  const handleTitleBlur = () => {
    if (skipNextBlurCommitRef.current) {
      skipNextBlurCommitRef.current = false;
      return;
    }
    commitScoreTitle();
  };

  // --- Live alphaTex editor handlers ---------------------------------------

  const handleEditorKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // Apply with Ctrl/Cmd+Enter straight from the textarea.
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      handleApplyDraft();
    }
  };

  // alphaTab 1.9 exposes print(width?, additionalSettings?): opens the
  // browser print dialog (choose "Save as PDF" for a PDF export). Called
  // synchronously inside the click handler — never after an await — so
  // browsers do not block the print popup.
  const handlePrint = () => {
    const api = apiRef.current;
    if (!api || !appliedTex.trim()) return;
    api.print();
  };

  // Client-side UTF-8 .alphatex download — no backend endpoint needed.
  // Downloads the *applied* tex (last successfully loaded score); the
  // filename prefers the \title embedded in it, then the prop title, then
  // a generic stem.
  const handleDownloadAlphatex = () => {
    const content = appliedTex.trim();
    if (!content) return;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${sanitizeFilename(
      extractTexTitle(appliedTex) ?? title ?? '',
    )}.alphatex`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  // Client-side Standard MIDI File (SMF1) export via alphaTab's public
  // `midi` namespace — replicates api.downloadMidi() internals but with our
  // own sanitized filename, consistent with Download .alphatex. Exports the
  // *applied* score (live alphaTex edits and the custom title included)
  // with its tempo and time signature, ready for visual rearranging in
  // MuseScore / TuxGuitar / Guitar Pro. (SMF1 has no per-note bends, which
  // our alphaTex never contains; note velocities are alphaTab defaults
  // since alphaTex encodes none.)
  const handleDownloadMidi = () => {
    const api = apiRef.current;
    if (!api || !api.score || !appliedTex.trim()) return;
    const midiFile = new alphaTab.midi.MidiFile();
    const handler = new alphaTab.midi.AlphaSynthMidiFileHandler(midiFile, true);
    new alphaTab.midi.MidiFileGenerator(api.score, api.settings, handler).generate();
    const binary = midiFile.toBinary();
    const blob = new Blob([binary], { type: 'audio/midi' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${sanitizeFilename(
      extractTexTitle(appliedTex) ?? title ?? '',
    )}.mid`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white shadow-sm">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handlePlayPause}
            disabled={!playerReady || !appliedTex}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {isPlaying ? 'Pause' : playerReady ? 'Play' : 'Loading Audio...'}
          </button>

          <button
            type="button"
            onClick={handleStop}
            disabled={!playerReady || !appliedTex}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Stop
          </button>

          <button
            type="button"
            onClick={handleDownloadAlphatex}
            disabled={!appliedTex.trim()}
            title="Download the current (last applied) score as a .alphatex text file"
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download .alphatex
          </button>

          <button
            type="button"
            onClick={handleDownloadMidi}
            disabled={!appliedTex.trim()}
            title="Download the current score as a Standard MIDI File (SMF1) for MuseScore / TuxGuitar / Guitar Pro — reflects the applied score, including your edits"
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download .mid
          </button>

          <button
            type="button"
            onClick={handlePrint}
            disabled={!appliedTex.trim()}
            title="Print the current score (choose 'Save as PDF' in the print dialog)"
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Print / PDF
          </button>

          <label className="ml-2 flex items-center gap-1.5 text-sm text-slate-600">
            <span>Speed</span>
            <select
              value={playbackSpeed}
              onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-sm text-slate-800 focus:border-indigo-500 focus:outline-none"
            >
              {SPEED_OPTIONS.map((speed) => (
                <option key={speed} value={speed}>
                  {speed.toFixed(2).replace(/\.00$/, '.0')}x
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* View Toggles */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium uppercase tracking-wide text-slate-400">
            Views
          </span>
          {(
            [
              ['notation', 'Notation'],
              ['tab', 'TAB'],
              ['jianpu', 'Jianpu'],
            ] as const
          ).map(([key, label]) => {
            const active = views[key];
            return (
              <button
                key={key}
                type="button"
                onClick={() => handleToggleView(key)}
                aria-pressed={active}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? 'border-indigo-600 bg-indigo-50 text-indigo-700'
                    : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                {label}
              </button>
            );
          })}

          {onReload && (
            <button
              type="button"
              onClick={onReload}
              disabled={loading}
              className="ml-2 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            >
              {loading ? 'Loading...' : 'Reload Sample'}
            </button>
          )}

          <button
            type="button"
            onClick={() => setEditorOpen((open) => !open)}
            aria-pressed={editorOpen}
            title="Edit the alphaTex source of the current score"
            className={`ml-2 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
              editorOpen
                ? 'border-indigo-600 bg-indigo-50 text-indigo-700'
                : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            {editorOpen ? 'Hide Editor' : 'Edit alphaTex'}
          </button>
        </div>
      </div>

      {/* Metadata Bar / Score Title */}
      {(appliedTex || title || bpm || timeSignature) && (
        <div className="flex flex-wrap items-center gap-4 border-b border-slate-100 bg-slate-50/70 px-4 py-2 text-xs text-slate-600">
          <label
            className="flex items-center gap-1.5"
            title="Rename the score (Enter to apply, Esc to revert)"
          >
            <span className="font-semibold uppercase tracking-wide text-slate-400">
              Score Title
            </span>
            <input
              type="text"
              value={titleInput}
              onChange={(event) => setTitleInput(event.target.value)}
              onBlur={handleTitleBlur}
              onKeyDown={handleTitleKeyDown}
              spellCheck={false}
              disabled={!appliedTex.trim()}
              placeholder="Untitled"
              className="w-56 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-semibold text-slate-800 focus:border-indigo-500 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-100 disabled:opacity-60"
            />
          </label>
          {bpm && <span>Tempo: {bpm} BPM</span>}
          {timeSignature && <span>Time: {timeSignature}</span>}
        </div>
      )}

      {/* Error Banner */}
      {renderError && (
        <div className="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-700">
          alphaTab Error: {renderError}
          <p className="mt-0.5 text-xs text-red-600">
            The previous score stays rendered and playable — fix the source
            below (or reset it) and apply again.
          </p>
        </div>
      )}

      {/* Pending new transcription while the editor holds unapplied edits */}
      {pendingNewTex && (
        <div className="flex flex-wrap items-center gap-2 border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-800">
          <span>A new transcription arrived while you have unapplied edits.</span>
          <button
            type="button"
            onClick={handleLoadNewScore}
            className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-800 transition hover:bg-amber-100"
          >
            Load new score
          </button>
          <button
            type="button"
            onClick={handleKeepMyEdits}
            className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-800 transition hover:bg-amber-100"
          >
            Keep my edits
          </button>
        </div>
      )}

      {/* Live alphaTex Editor Panel (collapsed by default) */}
      {editorOpen && (
        <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                alphaTex Source
              </span>
              {draft !== appliedTex && (
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
                  Unapplied edits
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {draft !== alphatex && (
                <button
                  type="button"
                  onClick={handleResetToGenerated}
                  className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-100"
                >
                  Reset to generated
                </button>
              )}
              <button
                type="button"
                onClick={handleApplyDraft}
                disabled={!draft.trim() || draft === appliedTex}
                className="rounded-md bg-indigo-600 px-3 py-1 text-xs font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                Apply (Ctrl+Enter)
              </button>
            </div>
          </div>
          <textarea
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={handleEditorKeyDown}
            spellCheck={false}
            wrap="off"
            rows={10}
            placeholder="alphaTex source, e.g. \title &quot;My Score&quot; ..."
            className="mt-2 w-full rounded-lg border border-slate-300 bg-white p-2 font-mono text-xs leading-relaxed text-slate-800 focus:border-indigo-500 focus:outline-none"
          />
          <p className="mt-1 text-xs text-slate-500">
            Applying invalid alphaTex shows an error banner but keeps the
            last valid score rendered, playable, and downloadable.
          </p>
        </div>
      )}

      {/* alphaTab Render Surface */}
      <div className="overflow-x-auto p-4">
        <div ref={containerRef} className="min-h-[220px] w-full" />
      </div>
    </section>
  );
}
