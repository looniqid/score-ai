export interface HealthResponse {
  status: string;
}

export interface MockScoreResponse {
  title: string;
  bpm: number;
  time_signature: string;
  instrument: string;
  alphatex: string;
}

// --- Step 3.2: POST /api/transcribe client ----------------------------------

export type TranscribeInstrument = 'guitar' | 'piano';
export type TranscribeQuantize = '8th' | '16th';
export type TranscribeMode = 'full' | 'lead';

export interface TranscribeParams {
  /** Selected audio/MIDI file (mutually exclusive with ``url``). */
  file?: File | null;
  /** Audio/website URL (mutually exclusive with ``file``). */
  url?: string;
  /** Manual tempo, or blank/null to let the backend auto-estimate. */
  bpm?: number | null;
  time_signature: string;
  instrument: TranscribeInstrument;
  quantize: TranscribeQuantize;
  /** Conversion mode: full arrangement (default) or single-note lead melody. */
  mode?: TranscribeMode;
  /** Optional per-request overrides (audio path only; omitted = server default). */
  advanced?: TranscribeAdvancedOptions;
}

// --- v2 Step 1/2: advanced transcription options (audio path only) -------------

export interface TranscribeAdvancedOptions {
  /** Override the server's USE_AUDIO_BEAT_TRACKING default. */
  use_audio_beat_tracking?: boolean;
  /** Override the server's OVERTONE_FILTER_ENABLED default. */
  overtone_filter_enabled?: boolean;
  /** Override the server's DROP_HIGH_OUT_OF_RANGE_NOTES default. */
  drop_high_out_of_range_notes?: boolean;
  /** Audio-path max fret (0-22); overrides MAX_GUITAR_FRET_AUDIO. */
  max_guitar_fret_audio?: number;
  /** Transcription backend id (e.g. "basic_pitch"); omitted = server default. */
  transcription_backend?: string;
  /** Sensitivity preset id (balanced/clean/sensitive); omitted = server default. */
  transcription_preset?: string;
}

export interface TranscribeBackendInfo {
  id: string;
  label: string;
  description: string;
  available: boolean;
  unavailable_reason?: string | null;
}

export interface TranscribePresetInfo {
  id: string;
  label: string;
  description: string;
}

export interface TranscribeOptionsResponse {
  use_audio_beat_tracking: boolean;
  overtone_filter_enabled: boolean;
  drop_high_out_of_range_notes: boolean;
  max_guitar_fret_audio: number;
  guitar_fret_min: number;
  guitar_fret_max: number;
  transcription_backend: string;
  transcription_preset: string;
  transcription_backends: TranscribeBackendInfo[];
  transcription_presets: TranscribePresetInfo[];
}

export interface TranscribeNote {
  /** Stable frontend key (server-assigned "n0", "n1", ... when omitted). */
  id?: string | null;
  pitch: number;
  start_s: number;
  end_s: number;
  velocity: number;
}

export interface TranscribeResponse {
  job_id: string;
  bpm: number;
  time_signature: string;
  instrument: string;
  alphatex: string;
  warnings: string[];
  /** v3.1: post-filter / pre-quantized notes feeding the piano roll. */
  notes: TranscribeNote[];
  /** v3.1: latest note end in seconds (0 when there are no notes). */
  duration_s: number;
}

// --- v3.1: piano-roll note re-entry client -----------------------------------

export interface NotesToAlphatexParams {
  title: string;
  tempo_bpm: number | null;
  time_signature: string;
  instrument: TranscribeInstrument;
  quantize: TranscribeQuantize;
  mode: TranscribeMode;
  /** Default true (backend): edited notes are the source of truth. */
  skip_cleanup?: boolean;
  notes: TranscribeNote[];
}

export interface NotesToAlphatexResponse {
  alphatex: string;
  bpm: number;
  time_signature: string;
  instrument: string;
  warnings: string[];
}

export interface NotesToMidiParams {
  title: string;
  tempo_bpm: number | null;
  instrument: TranscribeInstrument;
  notes: TranscribeNote[];
}

/**
 * POST /api/notes-to-alphatex: convert edited piano-roll notes into
 * validated alphaTex (converter stage only — no basic-pitch, no ffmpeg).
 */
export async function notesToAlphatex(
  params: NotesToAlphatexParams,
): Promise<NotesToAlphatexResponse> {
  let response: Response;
  try {
    response = await fetch('/api/notes-to-alphatex', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: params.title,
        tempo_bpm: params.tempo_bpm,
        time_signature: params.time_signature,
        instrument: params.instrument,
        quantize: params.quantize,
        mode: params.mode,
        skip_cleanup: params.skip_cleanup ?? true,
        notes: params.notes,
      }),
    });
  } catch {
    throw new Error(
      'Could not reach the backend. Make sure uvicorn is running on port 8000.',
    );
  }
  const payload = await readJsonBody(response);
  if (!response.ok) {
    const fallback =
      response.status === 502 || response.status === 504
        ? `Backend unreachable or timed out (HTTP ${response.status}). Make sure uvicorn is running on port 8000.`
        : `Applying piano-roll edits failed (HTTP ${response.status})`;
    throw new Error(extractApiErrorMessage(payload, fallback));
  }
  return payload as NotesToAlphatexResponse;
}

/**
 * POST /api/notes-to-midi: server-side velocity-preserving .mid export of
 * the edited note list (alphaTex encodes no velocities).
 */
export async function exportNotesToMidi(
  params: NotesToMidiParams,
): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch('/api/notes-to-midi', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: params.title,
        tempo_bpm: params.tempo_bpm,
        instrument: params.instrument,
        notes: params.notes,
      }),
    });
  } catch {
    throw new Error(
      'Could not reach the backend. Make sure uvicorn is running on port 8000.',
    );
  }
  if (!response.ok) {
    const payload = await readJsonBody(response);
    const fallback = `MIDI export failed (HTTP ${response.status})`;
    throw new Error(extractApiErrorMessage(payload, fallback));
  }
  return response.blob();
}

interface ApiErrorPayload {
  detail?: unknown;
}

/**
 * Turn a FastAPI error body into a readable user-facing message.
 *
 * Handles the three shapes the backend can produce:
 * - structured app errors: ``{ detail: { code, message } }``
 * - plain string detail: ``{ detail: "..." }``
 * - FastAPI request-validation 422s: ``{ detail: [{ msg, loc, ... }, ...] }``
 */
export function extractApiErrorMessage(
  payload: unknown,
  fallback: string,
): string {
  const detail = (payload as ApiErrorPayload | null)?.detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail.trim();
  }
  if (detail && typeof detail === 'object') {
    const message = (detail as { message?: unknown }).message;
    if (typeof message === 'string' && message.trim()) {
      return message.trim();
    }
    // FastAPI request-validation 422s: detail is an array of
    // { msg, loc: ["body", "field", ...], ... } — surface the field name.
    if (Array.isArray(detail)) {
      const parts = detail
        .map((item) => {
          if (!item || typeof item !== 'object') return null;
          const record = item as { msg?: unknown; loc?: unknown };
          const msg =
            typeof record.msg === 'string' && record.msg.trim() !== ''
              ? record.msg.trim()
              : null;
          if (!msg) return null;
          const loc = Array.isArray(record.loc)
            ? record.loc
                .filter(
                  (segment) =>
                    typeof segment === 'string' &&
                    segment !== 'body' &&
                    segment !== '',
                )
                .join('.')
            : '';
          return loc ? `${loc}: ${msg}` : msg;
        })
        .filter((part): part is string => part !== null);
      if (parts.length > 0) {
        return parts.join('; ');
      }
    }
  }
  return fallback;
}

async function readJsonBody(response: Response): Promise<unknown> {
  try {
    return (await response.json()) as unknown;
  } catch {
    return null;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch('/api/health');
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return response.json() as Promise<HealthResponse>;
}

export async function fetchMockScore(): Promise<MockScoreResponse> {
  const response = await fetch('/api/mock-score');
  if (!response.ok) {
    const payload = await readJsonBody(response);
    throw new Error(
      extractApiErrorMessage(
        payload,
        `Failed to fetch mock score (HTTP ${response.status})`,
      ),
    );
  }
  return response.json() as Promise<MockScoreResponse>;
}

export async function fetchTranscribeOptions(): Promise<TranscribeOptionsResponse> {
  const response = await fetch('/api/transcribe-options');
  if (!response.ok) {
    throw new Error(
      `Failed to fetch transcription options (HTTP ${response.status})`,
    );
  }
  return response.json() as Promise<TranscribeOptionsResponse>;
}

export async function transcribeAudio(
  params: TranscribeParams,
): Promise<TranscribeResponse> {
  // Never set Content-Type manually: the browser must generate the
  // multipart/form-data boundary itself.
  const formData = new FormData();
  if (params.file) {
    formData.append('file', params.file, params.file.name);
  } else if (params.url && params.url.trim()) {
    formData.append('url', params.url.trim());
  }
  formData.append('instrument', params.instrument);
  formData.append('time_signature', params.time_signature);
  formData.append('quantize', params.quantize);
  if (params.mode) {
    formData.append('mode', params.mode);
  }
  if (params.bpm != null) {
    formData.append('bpm', String(params.bpm));
  }
  // Advanced overrides: only append the fields actually set, so omitted
  // values fall back to the server defaults (the backend also treats
  // empty/whitespace-only fields as unset).
  if (params.advanced?.use_audio_beat_tracking !== undefined) {
    formData.append(
      'use_audio_beat_tracking',
      String(params.advanced.use_audio_beat_tracking),
    );
  }
  if (params.advanced?.overtone_filter_enabled !== undefined) {
    formData.append(
      'overtone_filter_enabled',
      String(params.advanced.overtone_filter_enabled),
    );
  }
  if (params.advanced?.drop_high_out_of_range_notes !== undefined) {
    formData.append(
      'drop_high_out_of_range_notes',
      String(params.advanced.drop_high_out_of_range_notes),
    );
  }
  if (params.advanced?.max_guitar_fret_audio != null) {
    formData.append(
      'max_guitar_fret_audio',
      String(params.advanced.max_guitar_fret_audio),
    );
  }
  if (params.advanced?.transcription_backend?.trim()) {
    formData.append(
      'transcription_backend',
      params.advanced.transcription_backend.trim(),
    );
  }
  if (params.advanced?.transcription_preset?.trim()) {
    formData.append(
      'transcription_preset',
      params.advanced.transcription_preset.trim(),
    );
  }

  let response: Response;
  try {
    response = await fetch('/api/transcribe', {
      method: 'POST',
      body: formData,
    });
  } catch {
    throw new Error(
      'Could not reach the backend. Make sure uvicorn is running on port 8000.',
    );
  }

  const payload = await readJsonBody(response);
  if (!response.ok) {
    // Proxy 502/504 responses (uvicorn down or timed out) usually carry an
    // empty or non-JSON body — readJsonBody returns null and we fall through
    // to a message that actually tells the user what to check.
    const fallback =
      response.status === 502 || response.status === 504
        ? `Backend unreachable or timed out (HTTP ${response.status}). Make sure uvicorn is running on port 8000.`
        : `Transcription failed (HTTP ${response.status})`;
    throw new Error(extractApiErrorMessage(payload, fallback));
  }
  return payload as TranscribeResponse;
}
