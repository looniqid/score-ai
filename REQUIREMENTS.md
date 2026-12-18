# REQUIREMENTS.md — Product Requirements & Acceptance Criteria

## 1. Product Goal

A lightweight web tool for guitar, piano, and general music learners: **Input a clean solo audio clip (or Bilibili URL) → auto-generate a playable, speed-adjustable score (Standard Notation / TAB / Jianpu) → use natural-language AI instructions to denoise, simplify fingering, transpose, or create practice versions.**

## 2. Target Scenarios & MVP Scope

* **Best Inputs**: Solo piano, clean acoustic guitar, unaccompanied vocals, or single-instrument melody clips (recommended: 15 sec – 3 min).
* **Out of Scope for MVP**:
  * Real-time high-accuracy multi-instrument stem separation for full mixes (reserved for Phase 3 via external Google Colab `htdemucs`).
  * Complex 3D visualization or real-time microphone pitch-following feedback.

---

## 3. Phased Functional Requirements

### Phase 1: Core Pipeline (Audio → `alphaTex` → Render & Play)

* **F1.1 Audio Import**: Drag-and-drop/upload local audio (`.mp3`, `.wav`, `.m4a`) or paste a Bilibili video URL (extracted via `yt-dlp`).
* **F1.2 Audio-to-MIDI**: Run `basic-pitch` (ONNX CPU) with configurable minimum note duration and confidence threshold to filter noise.
* **F1.3 MIDI-to-`alphaTex`**:
  * Toggle target view: **Guitar TAB (+ Standard Notation)** or **Piano/General (Standard Notation + Jianpu)**.
  * Quantize to grid using target BPM (auto-estimated or manual) and time signature (default `4/4`, grid `1/8` or `1/16`).
  * In guitar mode, use `tuttut` or fret-distance optimization for playable fingerings.
* **F1.4 `alphaTab` Rendering & Practice Player**:
  * Render Standard Notation, TAB, and Jianpu (with visibility toggles).
  * Play/Pause, cursor tracking, playback speed (`0.5x` – `1.25x`), and A-B loop.
  * Export options: copy raw `alphaTex`, download `.gp` or `.mid`.

### Phase 2: AI Arrangement & Editing (ILMU 50M Tokens)

* **F2.1 Natural-Language Editing**: Users can enter instructions such as:
  * *"Remove very short high-pitched notes that look like overtone artifacts."*
  * *"Transpose everything to C major and convert to beginner-friendly open chords / first position."*
  * *"Add likely chord symbols above each measure."*
  * *"Rewrite these measures as a slow arpeggio practice exercise."*
* **F2.2 Validation & Self-Healing Loop**: Backend sends current `alphaTex` + instruction to `ilmu-glm-5.3-flash`, validates the returned `alphaTex` via `alphatex_validator.py`, and auto-retries up to 2 times with validation errors if needed.
* **F2.3 History (Undo/Redo)**: Frontend keeps the last 5 `alphaTex` versions for instant rollback.

### Phase 3: Optional Extensions

* **F3.1 External Colab Stem Separation**: Forward full-mix songs to an external GPU endpoint running `htdemucs` before Phase 1.
* **F3.2 Collapsible `alphaTex` Code Editor**: Allow direct manual tweaking of the `alphaTex` source with live re-rendering.

---

## 4. Backend API Contracts

### `POST /api/transcribe`

* **Request (`multipart/form-data`)**:
  * `file`: audio file (optional, mutually exclusive with `url`)
  * `url`: Bilibili/audio URL (optional)
  * `bpm`: integer (optional, auto-estimated if omitted)
  * `time_signature`: string, default `"4/4"`
  * `instrument`: `"guitar"` | `"piano"` (default `"guitar"`)
  * `quantize`: `"8th"` | `"16th"` (default `"16th"`)
* **Response (`200 OK`)**:

```json
{
  "job_id": "uuid",
  "bpm": 88,
  "time_signature": "4/4",
  "instrument": "guitar",
  "alphatex": "\\title \"Untitled\"\n\\tempo 88\n...",
  "warnings": ["Measure 3 had minor duration rounding; padded with rest."]
}
```

### `POST /api/ai-arrange`

* **Request (`application/json`)**:

```json
{
  "alphatex": "\\title \"...\"\n...",
  "instruction": "Transpose to C major and remove obvious short ghost notes",
  "instrument": "guitar",
  "time_signature": "4/4"
}
```

* **Response (`200 OK`)**:

```json
{
  "alphatex": "\\title \"...\"\n...",
  "summary": "Lowered pitch by 2 semitones to C major and removed 4 ghost notes shorter than 1/32.",
  "attempts": 1,
  "valid": true,
  "validation_errors": [],
  "usage": {
    "model": "ilmu-glm-5.3-flash",
    "prompt_tokens": 820,
    "completion_tokens": 1140
  }
}
```

---

## 5. MVP Acceptance Criteria

1. Uploading a 30-second clean piano or guitar clip completes transcription on CPU in **under 20 seconds** and renders a playable score in the browser.
2. Playback supports speed adjustment (at least `0.5x` and `1.0x`) without noticeable lag.
3. Running one AI edit instruction (e.g., transpose or add chord symbols) returns valid `alphaTex` that **`alphaTab` renders without errors**, showing an edit summary and token usage.