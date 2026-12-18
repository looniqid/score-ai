# AGENTS.md — AI Coding Agent Guidelines & Project Constraints

> Place this file in the project root. Always read and follow these rules before executing any task.

## 1. Project Summary

A local CPU-first web application for **lightweight single-instrument audio transcription + AI arrangement/simplification** (`score-ai`).

* **Core Pipeline**: Audio file / Bilibili URL → `yt-dlp` → `basic-pitch` (ONNX CPU) → MIDI cleanup & beat quantization → `tuttut` (optional guitar fingering) → **`alphaTex` plain text** → Frontend `alphaTab` rendering/playback/speed loop → `ilmu-glm-5.3-flash` modifies `alphaTex` (denoising, simplification, transposition, chord annotations) gated by a deterministic Python validator.

## 2. Non-Negotiable Constraints

1. **Lock Python Version**: The backend MUST use a **Python 3.11** virtual environment. Do NOT upgrade to 3.12+ (`basic-pitch` 0.4.0 officially supports up to Python 3.11).
2. **No TensorFlow**: Audio-to-MIDI MUST use `basic-pitch[onnx]` (ONNX Runtime on CPU). Never install or depend on `tensorflow`.
   * **Windows + Python 3.11 caveat**: `basic-pitch==0.4.0`'s wheel metadata declares `tensorflow` as a hard dependency on this platform even though the ONNX inference path never imports it (all TF imports are guarded; the ONNX model ships inside the wheel). Install it as `python -m pip install --no-deps basic-pitch==0.4.0` plus the explicit non-TF runtime dependencies listed in `backend/requirements.txt`. `pip check` complaining about the missing `tensorflow` requirement is expected and harmless.
3. **Never Load `.mid` Directly in `alphaTab`**: `alphaTab` does not natively import raw MIDI files. The **Single Source of Truth** for backend output, frontend rendering, and LLM editing MUST be plain-text **`alphaTex`**.
4. **Do Not Delete Existing Architecture or Dependencies**: Only modify files explicitly requested by the current task. Do not remove validation logic, simplify state management, or swap core libraries without approval.
5. **Model Routing & Security**:
   * Runtime AI arrangement calls go through the ILMU OpenAI-compatible endpoint: `base_url="https://api.ilmu.ai/v1"`, default model **`ilmu-glm-5.3-flash`**, `reasoning_effort="medium"`.
   * **Never** hardcode API keys in code or logs. Always load `ILMU_API_KEY` from `.env`.
6. **All LLM Output Must Pass Validation**: Any `alphaTex` generated or modified by `ilmu-glm-5.3-flash` MUST pass the deterministic validator (`alphatex_validator.py`) before returning to the frontend. On failure, feed the exact errors back to the model and auto-retry (up to 2 times).

## 3. Tech Stack

* **Backend (`/backend`)**
  * Python 3.11 + FastAPI + Uvicorn + Pydantic v2
  * Audio Fetching: `yt-dlp` (requires system `ffmpeg`)
  * Audio-to-MIDI: `basic-pitch[onnx]==0.4.0` + `onnxruntime` + `pretty_midi`
  * Guitar TAB Fingering: `tuttut` (optional toggle, single-instrument mode)
  * LLM Client: `openai` SDK (pointed at `https://api.ilmu.ai/v1`)
  * Env Management: `python-dotenv`
* **Frontend (`/frontend`)**
  * Node.js 20+ + React 18/19 + TypeScript + Vite
  * Styling: Tailwind CSS
  * Score Rendering & Playback: `@coderline/alphatab` (built-in SoundFont playback & cursor tracking)

## 4. Directory Structure

```text
score-ai/
├── AGENTS.md
├── REQUIREMENTS.md
├── ARCHITECTURE_AND_WORKFLOW.md
├── .env.example
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point & routes
│   │   ├── config.py            # Environment & model settings
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── services/
│   │   │   ├── audio_fetcher.py # yt-dlp download & WAV conversion
│   │   │   ├── transcriber.py   # basic-pitch (ONNX) audio-to-MIDI
│   │   │   ├── midi_to_alphatex.py # Quantization, denoising, tuttut mapping & alphaTex export
│   │   │   ├── alphatex_validator.py # Deterministic duration/syntax validator
│   │   │   └── ai_arranger.py   # ilmu-glm-5.3-flash calls + retry loop
│   │   └── utils/
│   │       └── temp_files.py    # Temporary audio/MIDI cleanup
│   ├── tests/                   # pytest unit tests (validator & converter first)
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── components/
    │   │   ├── UploadPanel.tsx  # Audio upload / Bilibili URL input
    │   │   ├── ScoreViewer.tsx  # alphaTab wrapper (render, play, speed, loop)
    │   │   └── AiToolbar.tsx    # AI simplify, transpose, chord tagging toolbar
    │   ├── services/api.ts      # Backend API client
    │   └── App.tsx
    └── package.json
```

## 5. Development & Verification Commands

* **Backend tests**: Run `pytest -v` inside `/backend`
* **Backend server**: `uvicorn app.main:app --reload --port 8000`
* **Frontend server**: Run `npm run dev` inside `/frontend`
* **Before finishing a task**: Run unit tests for any converter/validator changes, and ensure `npm run build` passes with zero TypeScript errors for frontend changes.