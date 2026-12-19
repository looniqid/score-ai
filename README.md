# Score-AI

A local, CPU-first web app for **lightweight single-instrument transcription**: audio (or a Bilibili URL) in, a rendered, playable guitar/piano score out. The whole pipeline runs on your machine — no GPU, no PyTorch, no Demucs.

## Pipeline

```
audio file / URL
  → yt-dlp + ffmpeg        (download & normalize to WAV)
  → basic-pitch 0.4.0      (ONNX Runtime, CPU — audio-to-MIDI, no TensorFlow)
  → midi_to_alphatex       (denoising, overtone suppression, beat-synchronous quantization)
  → tuttut 0.0.7           (optional guitar fingering, single-instrument mode)
  → alphaTex plain text    (validated by a deterministic Python validator)
  → alphaTab frontend      (render, playback, speed control, view toggles)
```

`alphaTex` is the single source of truth: backend output, frontend rendering, and (future) AI arrangement edits all operate on the same plain text.

## Two input paths

* **Audio upload / URL** — the full pipeline above. Audio-specific heuristics are applied: harmonic overtone suppression (+12/+19/+24 semitones), the audio fret ceiling (`MAX_GUITAR_FRET_AUDIO`), dropping instead of octave-folding out-of-range notes, beat-tracking quantization, the post-fingering guard, and tie decluttering.
* **Direct `.mid` / `.midi` upload** — skips ffmpeg and basic-pitch entirely (fast path); the parsed `pretty_midi` data goes straight into the shared converter + validator. None of the audio-only heuristics above alter MIDI uploads: intentional high notes keep octave folding and the full 0–22 fret range, and the fixed tempo grid is used.

Both paths enforce the same duration cap (`MAX_AUDIO_DURATION_S`).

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
