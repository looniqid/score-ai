import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent as ReactDragEvent,
  type FormEvent,
} from 'react';
import type {
  TranscribeAdvancedOptions,
  TranscribeBackendInfo,
  TranscribeInstrument,
  TranscribeMode,
  TranscribeOptionsResponse,
  TranscribeParams,
  TranscribePresetInfo,
  TranscribeQuantize,
} from '../services/api';

const ACCEPTED_FILES = '.wav,.mp3,.m4a,.flac,.ogg,.aac,.mid,.midi';
const ACCEPTED_AUDIO_LABEL =
  '.wav · .mp3 · .m4a · .flac · .ogg · .aac · .mid · .midi';
const SOFT_MAX_BYTES = 50 * 1024 * 1024;
const MIDI_SOFT_MAX_BYTES = 10 * 1024 * 1024;
const BPM_MIN = 20;
const BPM_MAX = 300;

function isMidiFile(file: File): boolean {
  return /\.(mid|midi)$/i.test(file.name);
}

type SourceMode = 'file' | 'url';
type TimeSignatureOption = '4/4' | '3/4' | '6/8';
/** '' = Server default, 'on' = force on, 'off' = force off. */
type TriStateOption = '' | 'on' | 'off';

// Fallback bounds used until the server's live options arrive (the GET
// /api/transcribe-options fetch in App is non-fatal).
const FALLBACK_FRET_MIN = 0;
const FALLBACK_FRET_MAX = 22;
// Fallback engine/preset lists matching the backend registry defaults,
// used while the live options are loading (or when the fetch failed).
const FALLBACK_BACKENDS: TranscribeBackendInfo[] = [
  {
    id: 'basic_pitch',
    label: 'basic-pitch (ONNX, CPU)',
    description: '',
    available: true,
  },
];
const FALLBACK_PRESETS: TranscribePresetInfo[] = [
  { id: 'balanced', label: 'Balanced', description: '' },
  { id: 'clean', label: 'Clean', description: '' },
  { id: 'sensitive', label: 'Sensitive', description: '' },
];

const TIME_SIGNATURES: TimeSignatureOption[] = ['4/4', '3/4', '6/8'];

const INSTRUMENT_OPTIONS: Array<{ value: TranscribeInstrument; label: string }> = [
  { value: 'guitar', label: 'Guitar (TAB + Notation)' },
  { value: 'piano', label: 'Piano (Notation)' },
];

const QUANTIZE_OPTIONS: Array<{ value: TranscribeQuantize; label: string }> = [
  { value: '16th', label: '16th notes' },
  { value: '8th', label: '8th notes' },
];

const MODE_OPTIONS: Array<{ value: TranscribeMode; label: string }> = [
  { value: 'full', label: 'Full Arrangement' },
  { value: 'lead', label: 'Lead Melody' },
];

const SELECT_CLASS =
  'rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-800 focus:border-indigo-500 focus:outline-none';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function stripExtension(filename: string): string {
  return filename.replace(/\.[^.]+$/, '') || 'Untitled';
}

interface UploadPanelProps {
  onSubmit: (params: TranscribeParams) => void;
  transcribing: boolean;
  /** Live server defaults from GET /api/transcribe-options (null = loading/failed). */
  transcribeOptions?: TranscribeOptionsResponse | null;
}

export function UploadPanel({
  onSubmit,
  transcribing,
  transcribeOptions = null,
}: UploadPanelProps) {
  const [sourceMode, setSourceMode] = useState<SourceMode>('file');
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [instrument, setInstrument] = useState<TranscribeInstrument>('guitar');
  const [timeSignature, setTimeSignature] =
    useState<TimeSignatureOption>('4/4');
  const [quantize, setQuantize] = useState<TranscribeQuantize>('16th');
  const [mode, setMode] = useState<TranscribeMode>('full');
  const [bpmInput, setBpmInput] = useState('');
  // Advanced options (audio path only): '' = Server default.
  const [beatTracking, setBeatTracking] = useState<TriStateOption>('');
  const [overtoneFilter, setOvertoneFilter] = useState<TriStateOption>('');
  const [dropHighNotes, setDropHighNotes] = useState<TriStateOption>('');
  const [fretInput, setFretInput] = useState('');
  // '' = Server default engine / preset (resolved by the backend).
  const [engine, setEngine] = useState('');
  const [preset, setPreset] = useState('');

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Prevent the browser from navigating away when a file is dropped anywhere
  // outside the drop zone (the default behavior for unhandled drop events).
  useEffect(() => {
    const preventWindowDrop = (event: DragEvent) => {
      event.preventDefault();
    };
    window.addEventListener('dragover', preventWindowDrop);
    window.addEventListener('drop', preventWindowDrop);
    return () => {
      window.removeEventListener('dragover', preventWindowDrop);
      window.removeEventListener('drop', preventWindowDrop);
    };
  }, []);

  const bpmNumber = bpmInput.trim() === '' ? null : Number(bpmInput);
  const bpmValid =
    bpmNumber === null ||
    (Number.isInteger(bpmNumber) &&
      bpmNumber >= BPM_MIN &&
      bpmNumber <= BPM_MAX);
  const urlValid = /^https?:\/\/\S+$/.test(url.trim());
  // One-click half/double-time fixes for beat trackers that lock onto the
  // 8th-note pulse (e.g. 125 BPM detected for an actual 63 BPM song).
  const adjustBpm = (factor: number) => {
    if (bpmNumber === null) return;
    const next = Math.round(bpmNumber * factor);
    if (next < BPM_MIN || next > BPM_MAX) return;
    setBpmInput(String(next));
  };
  const bpmAdjustable =
    bpmNumber !== null &&
    Math.round(bpmNumber / 2) >= BPM_MIN &&
    Math.round(bpmNumber * 2) <= BPM_MAX;
  // MIDI uploads hit a much smaller (hard) backend limit than audio.
  const softLimit =
    file !== null && isMidiFile(file) ? MIDI_SOFT_MAX_BYTES : SOFT_MAX_BYTES;
  const oversize = file !== null && file.size > softLimit;

  // --- Advanced options (audio path only) ---------------------------------
  // All controls are disabled when a .mid/.midi file is selected: the
  // backend's fast path ignores them entirely.
  const midiSelected = sourceMode === 'file' && file !== null && isMidiFile(file);
  const fretMin = transcribeOptions?.guitar_fret_min ?? FALLBACK_FRET_MIN;
  const fretMax = transcribeOptions?.guitar_fret_max ?? FALLBACK_FRET_MAX;
  // Empty or whitespace-only input = "use the server default"; clearing the
  // input cleanly resets back to the default without blocking submit.
  const fretTrimmed = fretInput.trim();
  const fretNumber = fretTrimmed === '' ? null : Number(fretTrimmed);
  const fretValid =
    fretNumber === null ||
    (Number.isInteger(fretNumber) && fretNumber >= fretMin && fretNumber <= fretMax);
  const advancedDirty =
    beatTracking !== '' ||
    overtoneFilter !== '' ||
    dropHighNotes !== '' ||
    fretNumber !== null ||
    engine !== '' ||
    preset !== '';
  const advancedControlsDisabled = transcribing || midiSelected;
  // Engine/preset choices come live from GET /api/transcribe-options;
  // only available backends are selectable (unavailable ones are hidden).
  const backendChoices = (
    transcribeOptions?.transcription_backends ?? FALLBACK_BACKENDS
  ).filter((backend) => backend.available);
  const presetChoices = transcribeOptions?.transcription_presets ?? FALLBACK_PRESETS;

  const canSubmit =
    !transcribing &&
    bpmValid &&
    fretValid &&
    (sourceMode === 'file'
      ? file !== null
      : url.trim() !== '' && urlValid);

  const handleModeSwitch = (mode: SourceMode) => {
    if (transcribing || mode === sourceMode) return;
    setSourceMode(mode);
    // Clear the inactive source so the two inputs stay mutually exclusive.
    if (mode === 'file') {
      setUrl('');
    } else {
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const acceptFile = (selected: File | null) => {
    if (transcribing) return;
    setFile(selected);
    // The selection card is the source of truth; reset the hidden input
    // whenever the two would disagree (e.g. files picked via drag & drop).
    if (!selected && fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    acceptFile(event.target.files?.[0] ?? null);
  };

  const handleDrop = (event: ReactDragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    acceptFile(event.dataTransfer.files?.[0] ?? null);
  };

  const handleClearFile = () => {
    acceptFile(null);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) return;
    // Only include the advanced object when at least one override is set;
    // each set field is a real boolean/number so the API client appends
    // exactly the fields the user chose.
    const advanced: TranscribeAdvancedOptions | undefined = advancedDirty
      ? {
          ...(beatTracking !== ''
            ? { use_audio_beat_tracking: beatTracking === 'on' }
            : {}),
          ...(overtoneFilter !== ''
            ? { overtone_filter_enabled: overtoneFilter === 'on' }
            : {}),
          ...(dropHighNotes !== ''
            ? { drop_high_out_of_range_notes: dropHighNotes === 'on' }
            : {}),
          ...(fretNumber !== null ? { max_guitar_fret_audio: fretNumber } : {}),
          ...(engine !== '' ? { transcription_backend: engine } : {}),
          ...(preset !== '' ? { transcription_preset: preset } : {}),
        }
      : undefined;
    onSubmit({
      file: sourceMode === 'file' ? file : null,
      url: sourceMode === 'url' ? url.trim() : undefined,
      bpm: bpmNumber,
      time_signature: timeSignature,
      instrument,
      quantize,
      mode,
      advanced,
    });
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
    >
      {/* Source toggle (mutually exclusive) */}
      <div className="flex items-center gap-2">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-400">
          Source
        </span>
        <div className="flex rounded-lg border border-slate-300 p-0.5">
          {(
            [
              ['file', 'Audio File'],
              ['url', 'URL'],
            ] as const
          ).map(([mode, label]) => {
            const active = sourceMode === mode;
            return (
              <button
                key={mode}
                type="button"
                onClick={() => handleModeSwitch(mode)}
                disabled={transcribing}
                className={`rounded-md px-3 py-1 text-sm font-medium transition ${
                  active
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                } disabled:cursor-not-allowed disabled:opacity-60`}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Source input */}
      {sourceMode === 'file' ? (
        <div className="space-y-2">
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_FILES}
            onChange={handleFileChange}
            disabled={transcribing}
            className="hidden"
            id="audio-file-input"
          />
          <label
            htmlFor="audio-file-input"
            onDragOver={(event) => event.preventDefault()}
            onDrop={handleDrop}
            className="flex cursor-pointer flex-col items-center justify-center gap-1 rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40"
          >
            <span className="text-sm font-medium text-slate-700">
              Click to choose an audio or MIDI file, or drag &amp; drop it here
            </span>
            <span className="text-xs text-slate-500">
              {ACCEPTED_AUDIO_LABEL} — solo clips of 15 s to 3 min work best
            </span>
            <span className="text-xs text-slate-400">
              .mid / .midi files skip audio transcription and render much faster
            </span>
          </label>
          {file && (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm">
              <span className="min-w-0 truncate font-medium text-slate-800">
                {file.name}
                <span className="ml-2 font-normal text-slate-500">
                  {formatBytes(file.size)}
                </span>
              </span>
              <button
                type="button"
                onClick={handleClearFile}
                disabled={transcribing}
                className="shrink-0 rounded-md border border-slate-300 px-2 py-0.5 text-xs font-medium text-slate-600 transition hover:bg-slate-100 disabled:opacity-50"
              >
                Remove
              </button>
            </div>
          )}
          {oversize && file && (
            <p className="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-700 ring-1 ring-amber-200">
              {isMidiFile(file) ? (
                <>
                  This MIDI file is {formatBytes(file.size)}, larger than the{' '}
                  {MIDI_SOFT_MAX_BYTES / (1024 * 1024)} MB limit — the backend
                  will reject it. Split it into smaller sections first.
                </>
              ) : (
                <>
                  This file is {formatBytes(file.size)}, larger than the ~
                  {SOFT_MAX_BYTES / (1024 * 1024)} MB limit. The backend may
                  reject it — consider trimming or compressing the audio first.
                </>
              )}
            </p>
          )}
        </div>
      ) : (
        <div className="space-y-1">
          <label
            htmlFor="audio-url-input"
            className="text-sm font-medium text-slate-700"
          >
            Audio / Bilibili URL
          </label>
          <input
            id="audio-url-input"
            type="text"
            inputMode="url"
            placeholder="https://www.bilibili.com/video/..."
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            disabled={transcribing}
            className={`w-full rounded-md border px-3 py-2 text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none ${
              url.trim() !== '' && !urlValid
                ? 'border-red-300 focus:border-red-500'
                : 'border-slate-300 focus:border-indigo-500'
            } disabled:bg-slate-100`}
          />
          {url.trim() !== '' && !urlValid && (
            <p className="text-xs text-red-600">
              Enter a valid http:// or https:// URL.
            </p>
          )}
        </div>
      )}

      {/* Transcription controls */}
      <div className="flex flex-wrap items-end gap-4">
        <label className="flex flex-col gap-1 text-sm">
          <span className="font-medium text-slate-700">Instrument</span>
          <select
            value={instrument}
            onChange={(event) =>
              setInstrument(event.target.value as TranscribeInstrument)
            }
            disabled={transcribing}
            className={SELECT_CLASS}
          >
            {INSTRUMENT_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-sm">
          <span className="font-medium text-slate-700">Mode</span>
          <select
            value={mode}
            onChange={(event) => setMode(event.target.value as TranscribeMode)}
            disabled={transcribing}
            className={SELECT_CLASS}
          >
            {MODE_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-sm">
          <span className="font-medium text-slate-700">Time Signature</span>
          <select
            value={timeSignature}
            onChange={(event) =>
              setTimeSignature(event.target.value as TimeSignatureOption)
            }
            disabled={transcribing}
            className={SELECT_CLASS}
          >
            {TIME_SIGNATURES.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-sm">
          <span className="font-medium text-slate-700">Quantize</span>
          <select
            value={quantize}
            onChange={(event) =>
              setQuantize(event.target.value as TranscribeQuantize)
            }
            disabled={transcribing}
            className={SELECT_CLASS}
          >
            {QUANTIZE_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-sm">
          <span className="font-medium text-slate-700">
            BPM{' '}
            <span className="font-normal text-slate-400">(blank = auto)</span>
          </span>
          <div className="flex items-center gap-1">
            <input
              type="number"
              min={BPM_MIN}
              max={BPM_MAX}
              placeholder="Auto"
              value={bpmInput}
              onChange={(event) => setBpmInput(event.target.value)}
              disabled={transcribing}
              className={`w-24 rounded-md border px-2.5 py-1.5 text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none ${
                bpmValid
                  ? 'border-slate-300 focus:border-indigo-500'
                  : 'border-red-300 focus:border-red-500'
              } disabled:bg-slate-100`}
            />
            <button
              type="button"
              onClick={() => adjustBpm(0.5)}
              disabled={transcribing || !bpmAdjustable}
              title="Halve BPM (fix double-time detection)"
              className="rounded-md border border-slate-300 px-1.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              &divide;2
            </button>
            <button
              type="button"
              onClick={() => adjustBpm(2)}
              disabled={transcribing || !bpmAdjustable}
              title="Double BPM (fix half-time detection)"
              className="rounded-md border border-slate-300 px-1.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              &times;2
            </button>
          </div>
          {!bpmValid && (
            <span className="text-xs text-red-600">
              Enter {BPM_MIN}–{BPM_MAX} or leave blank.
            </span>
          )}
        </label>
      </div>

      {/* Advanced transcription options (audio path only) */}
      <details className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
        <summary className="cursor-pointer select-none text-sm font-medium text-slate-700">
          Advanced Options
          {advancedDirty && (
            <span className="ml-2 rounded-full bg-indigo-100 px-2 py-0.5 text-xs font-medium text-indigo-700 ring-1 ring-indigo-200">
              customized
            </span>
          )}
        </summary>
        <p className="mt-2 text-xs text-slate-500">
          These apply to the audio transcription path only. Leave everything
          on “Server default” to use the server’s configured values.
          {midiSelected && (
            <span className="ml-1 font-medium text-slate-600">
              Direct .mid/.midi uploads skip audio transcription, so these
              options are ignored for the selected file.
            </span>
          )}
        </p>
        <div className="mt-3 flex flex-wrap items-end gap-4">
          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">
              Transcription Engine
            </span>
            <select
              value={engine}
              onChange={(event) => setEngine(event.target.value)}
              disabled={advancedControlsDisabled}
              className={SELECT_CLASS}
            >
              <option value="">
                Server default (
                {transcribeOptions?.transcription_backend ?? 'basic_pitch'})
              </option>
              {backendChoices.map((backend) => (
                <option
                  key={backend.id}
                  value={backend.id}
                  title={backend.description || undefined}
                >
                  {backend.label}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">
              Sensitivity Preset
            </span>
            <select
              value={preset}
              onChange={(event) => setPreset(event.target.value)}
              disabled={advancedControlsDisabled}
              className={SELECT_CLASS}
            >
              <option value="">
                Server default (
                {transcribeOptions?.transcription_preset ?? 'balanced'})
              </option>
              {presetChoices.map((presetOption) => (
                <option
                  key={presetOption.id}
                  value={presetOption.id}
                  title={presetOption.description || undefined}
                >
                  {presetOption.label}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">Beat Tracking</span>
            <select
              value={beatTracking}
              onChange={(event) =>
                setBeatTracking(event.target.value as TriStateOption)
              }
              disabled={advancedControlsDisabled}
              className={SELECT_CLASS}
            >
              <option value="">
                Server default ({transcribeOptions
                  ? transcribeOptions.use_audio_beat_tracking
                    ? 'On'
                    : 'Off'
                  : 'loading…'})
              </option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">Overtone Filter</span>
            <select
              value={overtoneFilter}
              onChange={(event) =>
                setOvertoneFilter(event.target.value as TriStateOption)
              }
              disabled={advancedControlsDisabled}
              className={SELECT_CLASS}
            >
              <option value="">
                Server default ({transcribeOptions
                  ? transcribeOptions.overtone_filter_enabled
                    ? 'On'
                    : 'Off'
                  : 'loading…'})
              </option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">Drop High Notes</span>
            <select
              value={dropHighNotes}
              onChange={(event) =>
                setDropHighNotes(event.target.value as TriStateOption)
              }
              disabled={advancedControlsDisabled}
              className={SELECT_CLASS}
            >
              <option value="">
                Server default ({transcribeOptions
                  ? transcribeOptions.drop_high_out_of_range_notes
                    ? 'On'
                    : 'Off'
                  : 'loading…'})
              </option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-sm">
            <span className="font-medium text-slate-700">
              Max Fret{' '}
              <span className="font-normal text-slate-400">
                (blank = auto)
              </span>
            </span>
            <input
              type="number"
              min={fretMin}
              max={fretMax}
              step={1}
              placeholder={`Server default (${
                transcribeOptions?.max_guitar_fret_audio ?? '…'
              })`}
              value={fretInput}
              onChange={(event) => setFretInput(event.target.value)}
              disabled={advancedControlsDisabled}
              className={`w-40 rounded-md border px-2.5 py-1.5 text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none ${
                fretValid
                  ? 'border-slate-300 focus:border-indigo-500'
                  : 'border-red-300 focus:border-red-500'
              } disabled:bg-slate-100`}
            />
            {!fretValid && (
              <span className="text-xs text-red-600">
                Enter {fretMin}–{fretMax} or leave blank.
              </span>
            )}
          </label>
        </div>
      </details>

      {/* Submit */}
      <div className="flex items-center gap-3">
        <button
          type="submit"
          disabled={!canSubmit}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {transcribing && (
            <svg
              className="h-4 w-4 animate-spin"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <circle
                className="opacity-25"
                cx="12"
                cy="12"
                r="10"
                stroke="currentColor"
                strokeWidth="4"
              />
              <path
                className="opacity-75"
                fill="currentColor"
                d="M4 12a8 8 0 0 1 8-8v4a4 4 0 0 0-4 4H4z"
              />
            </svg>
          )}
          {transcribing ? 'Transcribing…' : 'Transcribe & Render'}
        </button>
        {transcribing && (
          <span className="text-xs text-slate-500">
            CPU transcription can take up to ~20 s for a 30 s clip — please
            wait.
          </span>
        )}
      </div>
    </form>
  );
}
