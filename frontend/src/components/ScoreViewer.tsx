import { useEffect, useRef, useState } from 'react';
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
    });

    api.error.on((err) => {
      console.error('[alphaTab error]', err);
      setRenderError(err.message || 'Failed to render alphaTex score.');
    });

    return () => {
      apiRef.current = null;
      api.destroy();
    };
  }, []);

  useEffect(() => {
    const api = apiRef.current;
    if (!api || !alphatex.trim()) return;
    setRenderError(null);
    api.tex(alphatex);
  }, [alphatex]);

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

  // Client-side UTF-8 .alphatex download — no backend endpoint needed.
  const handleDownloadAlphatex = () => {
    const content = alphatex.trim();
    if (!content) return;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${sanitizeFilename(title ?? '')}.alphatex`;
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
            disabled={!playerReady || !alphatex}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {isPlaying ? 'Pause' : playerReady ? 'Play' : 'Loading Audio...'}
          </button>

          <button
            type="button"
            onClick={handleStop}
            disabled={!playerReady || !alphatex}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Stop
          </button>

          <button
            type="button"
            onClick={handleDownloadAlphatex}
            disabled={!alphatex.trim()}
            title="Download the current score as a .alphatex text file"
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download .alphatex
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
        </div>
      </div>

      {/* Metadata Bar */}
      {(title || bpm || timeSignature) && (
        <div className="flex flex-wrap items-center gap-4 border-b border-slate-100 bg-slate-50/70 px-4 py-2 text-xs text-slate-600">
          {title && <span className="font-semibold text-slate-800">{title}</span>}
          {bpm && <span>Tempo: {bpm} BPM</span>}
          {timeSignature && <span>Time: {timeSignature}</span>}
        </div>
      )}

      {/* Error Banner */}
      {renderError && (
        <div className="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-700">
          alphaTab Error: {renderError}
        </div>
      )}

      {/* alphaTab Render Surface */}
      <div className="overflow-x-auto p-4">
        <div ref={containerRef} className="min-h-[220px] w-full" />
      </div>
    </section>
  );
}
