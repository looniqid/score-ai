import { useCallback, useEffect, useState } from 'react';
import {
  clearPianoRollDraft,
  PianoRollEditor,
  readPianoRollDraft,
  type PianoRollDraft,
  type RollMeta,
} from './components/PianoRollEditor';
import { ScoreViewer } from './components/ScoreViewer';
import { UploadPanel, stripExtension } from './components/UploadPanel';
import {
  fetchMockScore,
  fetchTranscribeOptions,
  notesToAlphatex,
  transcribeAudio,
  type MockScoreResponse,
  type TranscribeOptionsResponse,
  type TranscribeParams,
} from './services/api';
import type { RollNote } from './utils/pianoRollMath';
import { upsertCapoDirective } from './utils/texHeaders';

/** Unified score shape fed into the ScoreViewer (mock or transcription). */
interface ScoreData {
  alphatex: string;
  title?: string;
  bpm?: number;
  time_signature: string;
  instrument: string;
  source: 'mock' | 'transcription';
}

function mockToScoreData(mock: MockScoreResponse): ScoreData {
  return {
    alphatex: mock.alphatex,
    title: mock.title,
    bpm: mock.bpm,
    time_signature: mock.time_signature,
    instrument: mock.instrument,
    source: 'mock',
  };
}

export default function App() {
  const [score, setScore] = useState<ScoreData | null>(null);
  const [loading, setLoading] = useState(true);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [transcribeOptions, setTranscribeOptions] =
    useState<TranscribeOptionsResponse | null>(null);
  // Draft-session flag: true while ScoreViewer holds a transcribed or
  // restored score worth auto-saving to localStorage. Mock-only sessions
  // never write a draft, so casual visitors get no restore banner.
  const [draftActive, setDraftActive] = useState(false);
  // Generated tex of a restored draft: the raw source panel shows it instead
  // of the auto-loaded mock sample after a refresh + Restore.
  const [restoredDraft, setRestoredDraft] = useState<{
    generatedTex: string;
    title: string;
  } | null>(null);
  // --- v3.1: piano-roll state -------------------------------------------
  // Transcribed notes + score metadata for the editor; read once on mount,
  // a saved piano-roll draft (own localStorage key) survives a refresh.
  const [rollNotes, setRollNotes] = useState<RollNote[] | null>(null);
  const [rollMeta, setRollMeta] = useState<RollMeta | null>(null);
  // Pending restore decision for a saved piano-roll draft, read exactly once
  // on mount. While it is non-null the App-level Restore/Discard banner is
  // shown above the tab bar, so a refresh can reach the Piano Roll even
  // though the transcribed notes themselves are gone.
  const [rollDraftPrompt, setRollDraftPrompt] =
    useState<PianoRollDraft | null>(() => readPianoRollDraft());
  // The draft the user chose to restore (feeds PianoRollEditor).
  const [rollDraft, setRollDraft] = useState<PianoRollDraft | null>(null);
  const [view, setView] = useState<'score' | 'roll'>('score');
  const [applyingRoll, setApplyingRoll] = useState(false);
  // Mirrors of the live score title / capo (kept in sync by ScoreViewer)
  // so regenerating the tab from the piano roll preserves both.
  const [appliedTitle, setAppliedTitle] = useState('Untitled');
  const [capo, setCapo] = useState(0);

  // Fetch the live server defaults for the advanced options once on mount.
  // Non-fatal: the UploadPanel falls back to its static bounds and
  // "Server default" labels while this is null (e.g. backend offline).
  useEffect(() => {
    let cancelled = false;
    fetchTranscribeOptions()
      .then((options) => {
        if (!cancelled) setTranscribeOptions(options);
      })
      .catch(() => {
        /* options panel falls back to static defaults */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const loadSample = useCallback(async () => {
    setLoading(true);
    setError(null);
    setWarnings([]);
    // Reloading the mock sample ends any draft session.
    setDraftActive(false);
    setRestoredDraft(null);
    // ...including any unsaved piano-roll edits (separate storage key) and
    // their pending restore prompt.
    setRollNotes(null);
    setRollMeta(null);
    setRollDraft(null);
    setRollDraftPrompt(null);
    setView('score');
    setCapo(0);
    clearPianoRollDraft();
    try {
      const data = await fetchMockScore();
      setScore(mockToScoreData(data));
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to load mock score.';
      setError(message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSample();
  }, [loadSample]);

  const handleTranscribe = useCallback(async (params: TranscribeParams) => {
    setTranscribing(true);
    setError(null);
    setWarnings([]);
    try {
      const data = await transcribeAudio(params);
      const title = params.file ? stripExtension(params.file.name) : 'Untitled';
      setScore({
        alphatex: data.alphatex,
        title,
        bpm: data.bpm,
        time_signature: data.time_signature,
        instrument: data.instrument,
        source: 'transcription',
      });
      setWarnings(data.warnings);
      // v3.1: feed the extracted note list into the piano roll.
      setRollNotes(
        data.notes.map((note, index) => ({
          id: note.id ?? `n${index}`,
          pitch: note.pitch,
          start_s: note.start_s,
          end_s: note.end_s,
          velocity: note.velocity,
        })),
      );
      setRollMeta({
        title,
        tempo_bpm: data.bpm,
        time_signature: data.time_signature,
        instrument:
          data.instrument === 'piano' ? 'piano' : 'guitar',
        quantize: params.quantize,
        mode: params.mode ?? 'full',
      });
      setRollDraft(null);
      // A brand-new transcription supersedes any stale saved draft (and its
      // pending restore prompt) from the previous song; the editor's
      // notes-prop reset also clears its undo stack.
      setRollDraftPrompt(null);
      clearPianoRollDraft();
      setView('score');
      setAppliedTitle(title);
      setCapo(0); // a fresh transcription never carries a capo directive
      // A real transcription is a draft session: enable auto-save.
      setDraftActive(true);
      setRestoredDraft(null);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Transcription failed.';
      setError(message);
    } finally {
      setTranscribing(false);
    }
  }, []);

  const busy = loading || transcribing;

  // A stored draft was restored: treat the session as draft-active (the
  // auto-save re-writes the key) and keep the raw source panel honest by
  // showing the restored generated base instead of the mock sample.
  const handleDraftRestored = useCallback(
    (info: { generatedTex: string; title: string }) => {
      setDraftActive(true);
      setRestoredDraft(info);
      setAppliedTitle(info.title);
    },
    [],
  );

  // --- v3.1: apply edited piano-roll notes ----------------------------------
  // Regenerate the tab server-side (converter stage only, skip_cleanup on
  // by default so edited notes are the source of truth), then hand the new
  // tex to ScoreViewer through the normal alphatex prop: its dirty-draft
  // guard parks it behind the pending-score banner when the live alphaTex
  // editor holds unapplied edits, exactly like a fresh transcription.
  const handleApplyNotes = useCallback(
    async (editedNotes: RollNote[]): Promise<boolean> => {
      if (!rollMeta) return false;
      setApplyingRoll(true);
      setError(null);
      try {
        const response = await notesToAlphatex({
          title: appliedTitle,
          tempo_bpm: rollMeta.tempo_bpm,
          time_signature: rollMeta.time_signature,
          instrument: rollMeta.instrument,
          quantize: rollMeta.quantize,
          mode: rollMeta.mode,
          notes: editedNotes.map((note) => ({
            pitch: note.pitch,
            start_s: note.start_s,
            end_s: note.end_s,
            velocity: note.velocity,
          })),
        });
        // The converter does not emit \capo: re-upsert the live capo with
        // the exact directive semantics the ScoreViewer uses.
        const tex =
          capo > 0
            ? upsertCapoDirective(response.alphatex, capo)
            : response.alphatex;
        setScore((prev) =>
          prev
            ? {
                ...prev,
                alphatex: tex,
                bpm: response.bpm,
                title: appliedTitle,
              }
            : prev,
        );
        setRollMeta((prev) =>
          prev ? { ...prev, tempo_bpm: response.bpm } : prev,
        );
        setWarnings(response.warnings);
        setRollDraft(null);
        clearPianoRollDraft();
        // Applying over mock mode (or a restored draft session) produces a
        // server-generated score worth auto-saving: promote the session to
        // draft-active so the badge and the v1 auto-save reflect it.
        setDraftActive(true);
        setRestoredDraft(null);
        setView('score');
        return true;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Applying piano-roll edits failed.';
        setError(message);
        return false;
      } finally {
        setApplyingRoll(false);
      }
    },
    [rollMeta, appliedTitle, capo],
  );

  // ScoreViewer keeps the title/capo mirrors current (commits and restores
  // both notify), so a later piano-roll Apply bakes them into the request.
  const handleTitleMirror = useCallback((title: string) => {
    setAppliedTitle(title);
    setRollMeta((prev) => (prev ? { ...prev, title } : prev));
  }, []);

  const rollAvailable = rollNotes !== null || rollDraft !== null;

  // --- v3.1: saved piano-roll draft restore banner (App level) ----------------
  // A refresh loses the transcribed notes, but a saved score-ai:pianoroll:v1
  // draft is self-contained: this banner keeps it reachable without first
  // requiring a live Piano Roll tab.
  const handleRollDraftRestore = useCallback(() => {
    if (!rollDraftPrompt) return;
    setRollDraft(rollDraftPrompt);
    setRollDraftPrompt(null);
    setView('roll');
  }, [rollDraftPrompt]);

  const handleRollDraftDiscard = useCallback(() => {
    setRollDraftPrompt(null);
    clearPianoRollDraft();
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">
              Score-AI
            </h1>
            <p className="text-xs text-slate-500">
              Audio → alphaTex Transcription &amp; Practice Player
            </p>
          </div>
          {score?.source === 'transcription' ? (
            <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700 ring-1 ring-indigo-200">
              Transcription Ready
            </span>
          ) : draftActive ? (
            <span className="rounded-full bg-amber-50 px-3 py-1 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
              Draft Session
            </span>
          ) : (
            <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              Mock Sample Mode
            </span>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-6 py-6">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        {warnings.length > 0 && (
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
            <p className="font-medium">Transcription notes:</p>
            <ul className="mt-1 list-inside list-disc space-y-0.5">
              {warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </div>
        )}

        <UploadPanel
          onSubmit={(params) => void handleTranscribe(params)}
          transcribing={transcribing}
          transcribeOptions={transcribeOptions}
        />

        {/* v3.1: saved piano-roll draft prompt (App level, above the tabs) --
            reachable right after a refresh even though the transcribed notes
            are gone and the Piano Roll tab is therefore not yet available. */}
        {rollDraftPrompt && !rollAvailable && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
            <span>
              Unsaved piano-roll edits found
              {rollDraftPrompt.meta.title
                ? ` (“${rollDraftPrompt.meta.title}”)`
                : ''}
              , saved{' '}
              {(() => {
                try {
                  return new Date(rollDraftPrompt.savedAt).toLocaleString();
                } catch {
                  return 'earlier';
                }
              })()}
              . Restore them into the Piano Roll editor?
            </span>
            <button
              type="button"
              onClick={handleRollDraftRestore}
              className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-800 transition hover:bg-amber-100"
            >
              Restore
            </button>
            <button
              type="button"
              onClick={handleRollDraftDiscard}
              className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-800 transition hover:bg-amber-100"
            >
              Discard
            </button>
          </div>
        )}

        {/* v3.1: Score / Piano Roll view switcher (roll available only
            after a real transcription or a restored piano-roll draft). */}
        {rollAvailable && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setView('score')}
              aria-pressed={view === 'score'}
              className={`rounded-md border px-3 py-1.5 text-sm font-medium transition ${
                view === 'score'
                  ? 'border-indigo-600 bg-indigo-50 text-indigo-700'
                  : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
              }`}
            >
              Score
            </button>
            <button
              type="button"
              onClick={() => setView('roll')}
              aria-pressed={view === 'roll'}
              className={`rounded-md border px-3 py-1.5 text-sm font-medium transition ${
                view === 'roll'
                  ? 'border-indigo-600 bg-indigo-50 text-indigo-700'
                  : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
              }`}
            >
              Piano Roll
              {applyingRoll ? ' (applying...)' : ''}
            </button>
          </div>
        )}

        {/* Both panels stay mounted (hidden via CSS) so switching tabs never
            loses the alphaTab player/editor state or the piano-roll edits.
            ScoreViewer pauses playback while hidden and defensively
            re-renders when it becomes visible again. */}
        <div style={{ display: view === 'score' ? undefined : 'none' }}>
          <ScoreViewer
            alphatex={score?.alphatex ?? ''}
            title={score?.title}
            bpm={score?.bpm}
            timeSignature={score?.time_signature}
            onReload={() => void loadSample()}
            loading={busy}
            persistenceEnabled={draftActive}
            onDraftRestored={handleDraftRestored}
            onCapoChange={setCapo}
            onTitleChange={handleTitleMirror}
            hidden={view !== 'score'}
          />
        </div>

        {rollAvailable && (
          <div style={{ display: view === 'roll' ? undefined : 'none' }}>
            <PianoRollEditor
              notes={rollNotes}
              meta={rollMeta}
              restoredDraft={rollDraft}
              onApply={handleApplyNotes}
            />
          </div>
        )}

        {(score || restoredDraft) && (
          <details className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <summary className="cursor-pointer text-sm font-medium text-slate-700">
              Raw alphaTex Source
            </summary>
            <p className="mt-2 text-xs text-slate-400">
              Generated source (as returned by the server, or the restored
              draft's generated base) — use the score editor above to edit
              and apply live changes.
            </p>
            <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-900 p-3 text-xs text-slate-100">
              {restoredDraft?.generatedTex ?? score?.alphatex}
            </pre>
          </details>
        )}
      </main>
    </div>
  );
}

