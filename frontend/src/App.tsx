import { useCallback, useEffect, useState } from 'react';
import { ScoreViewer } from './components/ScoreViewer';
import { fetchMockScore, type MockScoreResponse } from './services/api';

export default function App() {
  const [score, setScore] = useState<MockScoreResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSample = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchMockScore();
      setScore(data);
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

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">
              Score-AI
            </h1>
            <p className="text-xs text-slate-500">
              Step 1 Scaffold — Static alphaTex Rendering &amp; Playback Verification
            </p>
          </div>
          <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
            Mock Sample Mode
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-6 py-6">
        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        <ScoreViewer
          alphatex={score?.alphatex ?? ''}
          title={score?.title}
          bpm={score?.bpm}
          timeSignature={score?.time_signature}
          onReload={() => void loadSample()}
          loading={loading}
        />

        {score && (
          <details className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <summary className="cursor-pointer text-sm font-medium text-slate-700">
              Raw alphaTex Source
            </summary>
            <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-900 p-3 text-xs text-slate-100">
              {score.alphatex}
            </pre>
          </details>
        )}
      </main>
    </div>
  );
}
