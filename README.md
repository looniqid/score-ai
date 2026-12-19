# Score-AI

A local, CPU-first web app for **lightweight single-instrument transcription**: audio (or a URL) in, a rendered, playable guitar/piano score out. The whole pipeline runs on your machine — no GPU, no PyTorch, no Demucs.

## Pipeline

```
audio file / URL
  → yt-dlp + ffmpeg        (download & normalize to WAV)
  → basic-pitch 0.4.0      (ONNX Runtime, CPU — audio-to-MIDI, no TensorFlow)
  → midi_to_alphatex       (denoising, overtone suppression, beat-synchronous quantization)
  → tuttut 0.0.7           (optional guitar fingering, single-instrument mode)
  → alphaTex plain text    (validated by a deterministic Python validator)
  → alphaTab frontend      (render, playback, speed control, view toggles, live alphaTex editing, print & downloads)
```

`alphaTex` is the single source of truth: backend output, frontend rendering, and (future) AI arrangement edits all operate on the same plain text.

## Two input paths

* **Audio upload / URL** — the full pipeline above. Audio-specific heuristics are applied: harmonic overtone suppression (+12/+19/+24 semitones), the audio fret ceiling (`MAX_GUITAR_FRET_AUDIO`), dropping instead of octave-folding out-of-range notes, beat-tracking quantization, the post-fingering guard, and tie decluttering.
* **Direct `.mid` / `.midi` upload** — skips ffmpeg and basic-pitch entirely (fast path); the parsed `pretty_midi` data goes straight into the shared converter + validator. None of the audio-only heuristics above alter MIDI uploads: intentional high notes keep octave folding and the full 0–22 fret range, and the fixed tempo grid is used.

Both paths enforce the same duration cap (`MAX_AUDIO_DURATION_S`).

## Workspace features

* **Live alphaTex editor** — a collapsed-by-default source panel under the score. Edit the alphaTex and **Apply** (button or **Ctrl/Cmd+Enter**); a parse failure keeps the last valid score rendered and playable while showing an inline error banner. **Reset to generated** restores the server output, and a new transcription that arrives while you hold unapplied edits never clobbers them (it waits behind a "Load new score / Keep my edits" banner).
* **Draft auto-save & restore** — transcription sessions auto-save the generated score, applied score, editor draft, and title to your browser's `localStorage` (debounced ~450 ms, versioned under `score-ai:draft:v1`, best-effort: quota/privacy errors and corrupted payloads are handled silently). After a page refresh a subtle banner offers **Restore** / **Discard** — restoring brings back the score, any unapplied editor edits, and the working **Reset to generated**. Mock-sample-only sessions never write a draft.
* **Score Title** — rename inline (Enter to apply, Esc to revert). The updated `\title "..."` syncs to the rendered score header, **Print / PDF**, and both download filenames.
* **Capo selector** — set a simulated capo (Off / 1–12) next to the Score Title. On TAB/stringed scores this inserts `\capo N`, shows `Capo. fret N` above the staff, and shifts playback, the notated staff, and the exported MIDI up by N semitones while keeping the TAB fret numbers unchanged. (Notes are deliberately not rewritten — auto-transposing written notes down could go below fret 0.) Setting it back to **Off** removes the `\capo` line. No pitch effect on piano scores.
* **Print / PDF** — opens the browser print dialog (choose "Save as PDF" to export).
* **Download .alphatex** — the applied score as plain text; the filename comes from its `\title`.
* **Download .mid** — client-side SMF1.0 export of the *applied* score (live alphaTex edits and custom title included) for visual rearranging in MuseScore / TuxGuitar / Guitar Pro. Trade-off: alphaTex encodes no velocities, so exported notes carry alphaTab's default velocities.
* **Advanced Options** (collapsed) — per-request audio-path overrides: beat tracking, overtone filter, high-note dropping, max fret, transcription engine, and sensitivity preset. Omitted/empty fields always mean "server default"; the controls are disabled for `.mid`/`.midi` uploads.

## Pluggable transcription backends & presets

Transcription engines live behind a small registry (`backend/app/services/transcription_backends.py`): every `TranscriptionBackend` exposes `id` / `label` / `description`, a cheap `availability()` check, and `transcribe_to_midi(wav, params) -> pretty_midi.PrettyMIDI`. The default (and currently only) registered backend is **`basic_pitch`** — the ICASSP 2022 model on ONNX Runtime (CPU, no TensorFlow). A future local CLI or remote GPU backend plugs into the *same* registry by implementing the two methods — an external engine that produces a `.mid` file simply parses it into a `pretty_midi.PrettyMIDI` in one line — without touching `main.py` or the converter.

`basic-pitch` sensitivity presets (request field `transcription_preset`, default `balanced`):

| Preset | `onset_threshold` | `frame_threshold` | `minimum_note_length` |
| --- | --- | --- | --- |
| `balanced` | env default (`0.5`) | env default (`0.3`) | env default (`127.7 ms`) |
| `clean` — fewer ghost notes | `0.65` | `0.45` | `160.0 ms` |
| `sensitive` — catches soft notes | `0.35` | `0.20` | `90.0 ms` |

`balanced` means "use the `BASIC_PITCH_*` env values" — identical to sending no preset — while `clean`/`sensitive` set absolute values. These thresholds are post-processing on the cached ONNX session's output frames, so all presets share one model with zero reload cost.

## API

* `POST /api/transcribe` — the main endpoint (audio file / URL / `.mid`/`.midi` upload → validated alphaTex). Optional per-request override form fields, all **audio-path only** and all resolving to the server env values when omitted, empty, or whitespace-only:
  `use_audio_beat_tracking`, `overtone_filter_enabled`, `drop_high_out_of_range_notes` (booleans), `max_guitar_fret_audio` (int 0–22), `transcription_backend`, `transcription_preset`.
  Malformed or unknown values return structured `422` errors (an unknown/unavailable backend or a misconfigured `TRANSCRIPTION_*` env default fails loudly). `.mid`/`.midi` uploads ignore every override and append a warning naming the ignored fields.
* `GET /api/transcribe-options` — live server defaults for every option above, plus the registered backends (with availability) and sensitivity presets; the frontend's Advanced Options panel is populated from it.

## Setup

### Backend (Python 3.11)

Requires Python **3.11** (not 3.12+), system `ffmpeg` on PATH (used by yt-dlp/normalization), and Node 20+ for the frontend.

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# basic-pitch must be installed WITHOUT its TensorFlow dependency
# (the ONNX path never imports it). `pip check` complaining about the
# missing tensorflow requirement afterwards is expected and harmless.
python -m pip install --no-deps basic-pitch==0.4.0
```

Copy `.env.example` to `.env` in the repo root and fill in your key:

```powershell
Copy-Item .env.example .env
```

Run the API server (from `backend/` with the venv active):

```powershell
uvicorn app.main:app --reload --port 8000
```

### Frontend (Node.js 20+)

```powershell
cd frontend
npm install
npm run dev
```

The Vite dev server proxies `/api` → `http://127.0.0.1:8000` (with a 600 s proxy timeout for long CPU transcriptions). Open http://localhost:5173.

### One-click start (Windows)

After the one-time backend venv and frontend `npm install` setup above, start everything from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
# add -NoBrowser to skip opening the browser automatically
```

The launcher pre-flights `backend\.venv` and `frontend\node_modules` (clean error + setup hints when missing), warns — without failing — when the repo-root `.env` is absent (AI arrangement features stay disabled until you copy `.env.example` to `.env`), and skips either server when its port (`8000` / `5173`) is already in use, so repeated runs never spawn duplicate windows. uvicorn and Vite each run in their own titled PowerShell window; stop them by closing the windows. The script never modifies any file.

## Environment variables

Loaded by `python-dotenv` from the repo-root `.env` (see `backend/app/config.py` and `.env.example`; defaults shown):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ILMU_API_KEY` | *(required for AI arrangement)* | Key for the ILMU OpenAI-compatible endpoint |
| `ILMU_BASE_URL` | `https://api.ilmu.ai/v1` | LLM endpoint base URL |
| `ILMU_MODEL` | `ilmu-glm-5.3-flash` | Model used for arrangement edits |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins |
| `MAX_UPLOAD_MB` | `50` | Max audio upload size (MB) |
| `MAX_AUDIO_DURATION_S` | `300` | Max audio/MIDI duration in seconds |
| `MAX_MIDI_UPLOAD_MB` | `10` | Max `.mid`/`.midi` upload size (MB) |
| `TEMP_DIR` | *(unset)* | Override for the temp workspace root |
| `BASIC_PITCH_ONSET_THRESHOLD` | `0.5` | basic-pitch onset threshold |
| `BASIC_PITCH_FRAME_THRESHOLD` | `0.3` | basic-pitch frame threshold |
| `BASIC_PITCH_MIN_NOTE_LENGTH_MS` | `127.7` | basic-pitch minimum note length (ms) |
| `MIN_NOTE_DURATION_S` | `0.09` | Converter ghost-note duration threshold (s) |
| `MIN_NOTE_VELOCITY` | `20` | Converter ghost-note velocity threshold (0–127) |
| `SAME_PITCH_MERGE_GAP_MS` | `60` | Same-pitch fragment merge gap (ms) |
| `MAX_CHORD_VOICES` | `6` | Max simultaneous chord voices per beat |
| `MAX_CHORD_FRET_SPAN` | `5` | Max fret span within one chord (open strings excluded) |
| `BPM_PREFERRED_MIN` | `55` | Min estimated BPM before half-time folding |
| `BPM_PREFERRED_MAX` | `160` | Max estimated BPM before double-time folding |
| `OVERTONE_FILTER_ENABLED` | `true` | Drop weak +12/+19 semitone overtones |
| `OVERTONE_ONSET_WINDOW_MS` | `50` | Overtone onset window (ms) |
| `OVERTONE_VELOCITY_RATIO` | `0.85` | Overtone velocity ratio (0–1.5) |
| `OVERTONE_SUSTAIN_VELOCITY_RATIO` | `1.0` | Delayed-sustain overtone velocity ratio (0–1.5) |
| `LEAD_CLUSTER_WINDOW_MS` | `50` | Lead-melody onset clustering window (ms) |
| `DROP_HIGH_OUT_OF_RANGE_NOTES` | `true` | Drop (not octave-fold) notes above MIDI 86 on the audio path |
| `MAX_GUITAR_FRET_AUDIO` | `22` | Fret ceiling for the audio path (high E open = MIDI 64) |
| `SAVE_DEBUG_MIDI_DIR` | *(unset = disabled)* | Save basic-pitch's raw unfiltered MIDI to `<dir>/<title>_raw.mid` |
| `USE_AUDIO_BEAT_TRACKING` | `true` | Quantize the audio path on a real beat grid (librosa `beat_track`) |
| `TRANSCRIPTION_BACKEND` | `basic_pitch` | Default transcription backend id (must exist in the backend registry; unknown → 422) |
| `TRANSCRIPTION_PRESET` | `balanced` | Default sensitivity preset (`balanced` / `clean` / `sensitive`) |

## Continuous integration

`.github/workflows/ci.yml` runs on every push / pull request to `main` with two independent jobs:

* **backend** (Ubuntu, Python 3.11, pip cache) — installs `requirements.txt` plus `--no-deps basic-pitch==0.4.0` (the same TensorFlow-free install as locally) and runs the fast suite `pytest -m "not slow"`. The 9 `slow` tests need real `ffmpeg` and basic-pitch ONNX CPU inference and stay local; CI never hangs on model downloads or missing binaries.
* **frontend** (Ubuntu, Node 22, npm cache) — `npm ci` + `npm run build` (`tsc -b && vite build`).

## Verification

```powershell
# Backend tests (from backend/ with the venv active)
cd backend
pytest -q

# Frontend type-check + production build
cd frontend
npm run build
```

## Known limitations

`basic-pitch` is a lightweight ONNX model: its accuracy drops on **polyphonic fingerstyle audio** (dense simultaneous bass + melody + harmonics), where it can miss quiet inner voices or hallucinate overtone ghosts. For tricky pieces, prefer exporting a clean `.mid` from your notation/DAW software and uploading that directly — the MIDI fast path keeps every note intact and renders much faster.
