# ARCHITECTURE_AND_WORKFLOW.md — System Architecture, Workflow & AI Collaboration

## 1. Data Flow Diagram

```text
[Audio File / Bilibili URL]
        │
        ▼
  audio_fetcher.py (yt-dlp + ffmpeg → 22050Hz mono WAV)
        │
        ▼
  transcriber.py (basic-pitch 0.4.0 ONNX CPU → raw MIDI)
        │
        ▼
  midi_to_alphatex.py (quantization + ghost-note filter + optional tuttut fingering)
        │
        ▼
  alphatex_validator.py (deterministic checks: beat durations, time sig, fret bounds)
        │
        ├──────────────────────────────┐
        ▼                              ▼
  Frontend alphaTab player        ai_arranger.py (ilmu-glm-5.3-flash)
  (Notation / TAB / Jianpu /      ▲   │  Natural-language edit:
   speed / A-B loop)              └───┘  denoise / transpose / simplify / chords
                               (auto-retry ≤2 times on validation failure)
```

---

## 2. Key Pitfalls to Avoid

1. **`alphaTex` Syntax Basics**:
   * Metadata headers start with backslash: `\title "Name"`, `\tempo 88`, `\ts 4 4`, `\instrument guitar` (or `piano`).
   * Measures are separated by `|`.
   * Guitar note syntax: `fret.string.duration` (e.g., `3.2.4` = fret 3, string 2, quarter note; `r.4` = quarter rest; chords in parentheses like `(0.1 1.2 0.3).4`).
   * Always test against the actual `alphaTab` 1.9.x parser, as it is strict on durations and brackets.
2. **`basic-pitch` Compatibility**:
   * Use **Python 3.11** strictly.
   * Install with: `pip install "basic-pitch[onnx]==0.4.0" onnxruntime`.
3. **Bilibili Audio Fetching (`yt-dlp`)**:
   * Requires system `ffmpeg`. Convert extracted audio to mono 22050Hz `.wav` to reduce size and speed up transcription.
4. **ILMU API Parameters**:
   * `base_url`: `https://api.ilmu.ai/v1`
   * Default reasoning effort in Console UI: **`medium`**. In API code, pass `reasoning_effort` explicitly.

---

## 3. Model Routing Plan (Optimizing 50M Tokens)

| Development Step | Recommended Model | Effort | Focus |
| :--- | :--- | :---: | :--- |
| **Step 1: Project Scaffold** | Antigravity (or `ilmu-glm-5.3-flash`) | `medium` | Directory setup, FastAPI `/health` + mock `alphaTex`, Vite + React + `alphaTab` playable demo. |
| **Step 2: Converter & Validator** | **`ilmu-glm-5.3`** | `high` | Implement `midi_to_alphatex.py`, `alphatex_validator.py`, and `pytest` unit tests (4/4, 3/4, rests, fret bounds). |
| **Step 3: Audio Pipeline** | `ilmu-glm-5.3-flash` | `medium` | Implement `audio_fetcher.py`, `transcriber.py`, `/api/transcribe`, and temp file cleanup. |
| **Step 4: AI Arrangement Loop** | `ilmu-glm-5.3-flash` | `medium` | Implement `ai_arranger.py` with ILMU API, auto-retry (≤2), and token usage logging. |
| **Step 5: Frontend Polish** | `ilmu-glm-5.3-flash` | `medium` | Upload panel, speed/A-B loop, Jianpu/TAB toggles, Undo/Redo, error handling. |