import { useCallback, useEffect, useState } from 'react';
import { ScoreViewer } from './components/ScoreViewer';
import { UploadPanel, stripExtension } from './components/UploadPanel';
import {
  fetchMockScore,
  fetchTranscribeOptions,
  transcribeAudio,
  type MockScoreResponse,
  type TranscribeOptionsResponse,
  type TranscribeParams,
} from './services/api';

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
    },
    [],
  );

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

        <ScoreViewer
          alphatex={score?.alphatex ?? ''}
          title={score?.title}
          bpm={score?.bpm}
          timeSignature={score?.time_signature}
          onReload={() => void loadSample()}
          loading={busy}
          persistenceEnabled={draftActive}
          onDraftRestored={handleDraftRestored}
        />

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

