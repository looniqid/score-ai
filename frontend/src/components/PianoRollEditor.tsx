import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { exportNotesToMidi } from '../services/api';
import {
  GUITAR_MAX_PITCH,
  GUITAR_MIN_PITCH,
  UndoStack,
  clamp,
  cloneNotes,
  framePitchRange,
  nextNoteId,
  notesEqual,
  pitchFrequency,
  pitchToY,
  snapStepSeconds,
  snapTime,
  timeToPx,
  yToPitch,
  type PitchFrame,
  type RollNote,
  type SnapMode,
} from '../utils/pianoRollMath';

/** Score parameters captured from the transcription for deterministic re-entry. */
export interface RollMeta {
  title: string;
  tempo_bpm: number;
  time_signature: string;
  instrument: 'guitar' | 'piano';
  quantize: '8th' | '16th';
  mode: 'full' | 'lead';
}

// --- localStorage draft (separate key; score-ai:draft:v1 is untouched) -------

const DRAFT_KEY = 'score-ai:pianoroll:v1';
const DRAFT_SCHEMA_VERSION = 1;
const DRAFT_SAVE_DEBOUNCE_MS = 450;
const DRAFT_MAX_BYTES = 512 * 1024;

/** Versioned localStorage payload for unsaved piano-roll edits. */
export interface PianoRollDraft {
  v: number;
  /** The transcribed (or last applied) base notes to Discard back to. */
  base: RollNote[];
  /** The current (possibly dirty) edited notes. */
  notes: RollNote[];
  meta: RollMeta;
  savedAt: number;
}

function isValidRollNote(value: unknown): value is RollNote {
  if (typeof value !== 'object' || value === null) return false;
  const n = value as Record<string, unknown>;
  return (
    typeof n.id === 'string' &&
    typeof n.pitch === 'number' &&
    typeof n.start_s === 'number' &&
    typeof n.end_s === 'number' &&
    typeof n.velocity === 'number'
  );
}

function isValidRollMeta(value: unknown): value is RollMeta {
  if (typeof value !== 'object' || value === null) return false;
  const m = value as Record<string, unknown>;
  return (
    typeof m.title === 'string' &&
    typeof m.tempo_bpm === 'number' &&
    typeof m.time_signature === 'string' &&
    (m.instrument === 'guitar' || m.instrument === 'piano') &&
    (m.quantize === '8th' || m.quantize === '16th') &&
    (m.mode === 'full' || m.mode === 'lead')
  );
}

function isValidDraft(value: unknown): value is PianoRollDraft {
  if (typeof value !== 'object' || value === null) return false;
  const d = value as Record<string, unknown>;
  return (
    d.v === DRAFT_SCHEMA_VERSION &&
    Array.isArray(d.base) &&
    d.base.every(isValidRollNote) &&
    Array.isArray(d.notes) &&
    d.notes.every(isValidRollNote) &&
    isValidRollMeta(d.meta) &&
    typeof d.savedAt === 'number' &&
    (d.notes as RollNote[]).length > 0
  );
}

/** Read the saved piano-roll draft; every failure mode collapses to null. */
export function readPianoRollDraft(): PianoRollDraft | null {
  try {
    const raw = window.localStorage.getItem(DRAFT_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    return isValidDraft(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/** Best-effort draft removal. */
export function clearPianoRollDraft(): void {
  try {
    window.localStorage.removeItem(DRAFT_KEY);
  } catch {
    /* ignore */
  }
}

function writePianoRollDraft(payload: PianoRollDraft): void {
  try {
    const raw = JSON.stringify(payload);
    // Size guard: skip the save instead of risking quota errors on very
    // long songs (1,500 notes is roughly 90-150 KB, under the cap).
    if (raw.length > DRAFT_MAX_BYTES) return;
    window.localStorage.setItem(DRAFT_KEY, raw);
  } catch {
    /* private mode / quota exceeded: skip this save */
  }
}

// --- native Web Audio preview (zero deps, guarded) ---------------------------

let previewCtx: AudioContext | null = null;

/**
 * Tiny plucked-envelope preview of one note. Created lazily inside a user
 * gesture (autoplay policy) and silently disabled when AudioContext is
 * blocked or construction throws.
 */
function playPreview(pitch: number): void {
  try {
    if (previewCtx === null) {
      const Ctor: typeof AudioContext | undefined =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctor) return;
      previewCtx = new Ctor();
    }
    if (previewCtx.state === 'suspended') {
      void previewCtx.resume().catch(() => {
        /* preview stays silent */
      });
    }
    const now = previewCtx.currentTime;
    const osc = previewCtx.createOscillator();
    const gain = previewCtx.createGain();
    osc.type = 'triangle';
    osc.frequency.value = pitchFrequency(pitch);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.22, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
    osc.connect(gain).connect(previewCtx.destination);
    osc.start(now);
    osc.stop(now + 0.4);
  } catch {
    /* AudioContext blocked: preview silently disabled */
  }
}

// --- canvas constants & helpers ----------------------------------------------

const ROLL_HEIGHT = 360;
const VELOCITY_HEIGHT = 72;
const GUTTER_WIDTH = 40;
const PX_PER_SEMI = 14;
const MIN_PX_PER_SEC = 24;
const MAX_PX_PER_SEC = 400;
const MIN_NOTE_DURATION_S = 0.05;
const RESIZE_EDGE_PX = 7;

/** Size a canvas for HiDPI (devicePixelRatio) and return the scaled context. */
function prepareCanvas(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  cssHeight: number,
): CanvasRenderingContext2D | null {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
  canvas.width = Math.max(1, Math.round(cssWidth * dpr));
  canvas.height = Math.max(1, Math.round(cssHeight * dpr));
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

const OPEN_STRING_PITCHES = [64, 59, 55, 50, 45, 40];
const PITCH_NAMES = [
  'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B',
];

function pitchName(pitch: number): string {
  return `${PITCH_NAMES[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
}

/** Local (x, y) coordinates of a pointer event relative to a canvas. */
function localPoint(
  canvas: HTMLCanvasElement,
  event: { clientX: number; clientY: number },
): { x: number; y: number } {
  const rect = canvas.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

/** Front-most note under the given roll-canvas coordinates (or null). */
function noteAt(
  notes: readonly RollNote[],
  x: number,
  y: number,
  pxPerSec: number,
  frame: PitchFrame,
): RollNote | null {
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i];
    const nx = timeToPx(n.start_s, pxPerSec);
    const ny = pitchToY(n.pitch, frame.top, PX_PER_SEMI);
    const w = Math.max(4, (n.end_s - n.start_s) * pxPerSec);
    if (x >= nx && x <= nx + w && y >= ny && y <= ny + PX_PER_SEMI) return n;
  }
  return null;
}

interface MoveOrigin {
  start_s: number;
  end_s: number;
  pitch: number;
}

type DragGesture =
  | { kind: 'move'; origins: Map<string, MoveOrigin>; x0: number; y0: number }
  | { kind: 'resize'; id: string; end_s: number; x0: number }
  | { kind: 'select'; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'velocity'; id: string };

interface PianoRollEditorProps {
  /** Original transcribed notes (null after a refresh + draft restore). */
  notes: RollNote[] | null;
  meta: RollMeta | null;
  /** Draft auto-restored from localStorage after a page refresh. */
  restoredDraft: PianoRollDraft | null;
  /** Apply the edited notes; resolves true when the score was regenerated. */
  onApply: (notes: RollNote[]) => Promise<boolean>;
}

const SNAP_OPTIONS: SnapMode[] = ['off', '1/8', '1/16'];

export function PianoRollEditor({
  notes,
  meta,
  restoredDraft,
  onApply,
}: PianoRollEditorProps) {
  const rollCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const velocityCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gutterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const sectionRef = useRef<HTMLElement | null>(null);

  const undoRef = useRef(new UndoStack<RollNote[]>());
  const workingRef = useRef<RollNote[]>([]);
  const frameRef = useRef<PitchFrame>(
    framePitchRange((notes ?? restoredDraft?.notes ?? []).map((n) => n.pitch)),
  );
  const gestureRef = useRef<DragGesture | null>(null);
  const notesPropRef = useRef<RollNote[] | null>(notes);

  const [working, setWorking] = useState<RollNote[]>(() =>
    cloneNotes(notes ?? restoredDraft?.notes ?? []),
  );
  const [base, setBase] = useState<RollNote[]>(() =>
    cloneNotes(notes ?? restoredDraft?.base ?? []),
  );
  const [selectedIds, setSelectedIds] = useState<ReadonlySet<string>>(
    new Set<string>(),
  );
  const [frameState, setFrameState] = useState<PitchFrame>(
    framePitchRange((notes ?? restoredDraft?.notes ?? []).map((n) => n.pitch)),
  );
  const [snap, setSnap] = useState<SnapMode>('1/16');
  const [pxPerSec, setPxPerSec] = useState(120);
  const [containerWidth, setContainerWidth] = useState(720);
  const [undoInfo, setUndoInfo] = useState({ undo: false, redo: false });
  const [applying, setApplying] = useState(false);
  const [downloadingMidi, setDownloadingMidi] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [restoredAt, setRestoredAt] = useState<number | null>(
    restoredDraft ? restoredDraft.savedAt : null,
  );

  workingRef.current = working;
  frameRef.current = frameState;

  const activeMeta = meta ?? restoredDraft?.meta ?? null;
  const tempo = activeMeta?.tempo_bpm ?? 120;
  const beatsPerBar = useMemo(() => {
    const num = Number((activeMeta?.time_signature ?? '4/4').split('/')[0]);
    return Number.isFinite(num) && num >= 1 ? num : 4;
  }, [activeMeta?.time_signature]);

  const durationS = useMemo(() => {
    if (working.length === 0) return (4 * beatsPerBar * 60) / tempo;
    return Math.max(
      (4 * beatsPerBar * 60) / tempo,
      ...working.map((n) => n.end_s),
    );
  }, [working, beatsPerBar, tempo]);

  const canvasWidth = Math.max(
    200,
    Math.round((durationS + (2 * 60) / tempo) * pxPerSec),
    containerWidth - GUTTER_WIDTH,
  );

  const [selectBox, setSelectBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);

  // --- measurement (ResizeObserver handles tab switches / window resizes) ---
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const update = () => setContainerWidth(Math.max(200, el.clientWidth));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // A new transcription arrived: reset the whole edit session.
  useEffect(() => {
    if (notesPropRef.current === notes) return;
    notesPropRef.current = notes;
    if (notes) {
      const fresh = cloneNotes(notes);
      setWorking(fresh);
      setBase(cloneNotes(notes));
      setSelectedIds(new Set());
      setFrameState(framePitchRange(fresh.map((n) => n.pitch)));
      undoRef.current.clear();
      setUndoInfo({ undo: false, redo: false });
      setRestoredAt(null);
      setSelectBox(null);
      clearPianoRollDraft();
    }
  }, [notes]);

  // Auto reframe (vertical) only when notes escape the current frame, so
  // dragging never makes the view jump.
  useEffect(() => {
    if (working.length === 0) return;
    let lo = Infinity;
    let hi = -Infinity;
    for (const n of working) {
      lo = Math.min(lo, n.pitch);
      hi = Math.max(hi, n.pitch);
    }
    if (lo < frameState.bottom || hi > frameState.top) {
      setFrameState(framePitchRange(working.map((n) => n.pitch)));
    }
  }, [working, frameState]);

  // --- drawing (one rAF-coalesced redraw per state change) -------------------

  const draw = useCallback(() => {
    const roll = rollCanvasRef.current;
    const velocity = velocityCanvasRef.current;
    const gutter = gutterCanvasRef.current;
    if (!roll || !velocity || !gutter) return;
    const ctx = prepareCanvas(roll, canvasWidth, ROLL_HEIGHT);
    if (!ctx) return;
    const frame = frameRef.current;
    const beatS = 60 / tempo;
    const snapStep = snapStepSeconds(snap, tempo);

    // Background + guitar playable-range band (E2-E6).
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvasWidth, ROLL_HEIGHT);
    if (activeMeta?.instrument === 'guitar') {
      const topY = pitchToY(GUITAR_MAX_PITCH, frame.top, PX_PER_SEMI);
      const botY = pitchToY(GUITAR_MIN_PITCH, frame.top, PX_PER_SEMI);
      ctx.fillStyle = 'rgba(99, 102, 241, 0.06)';
      ctx.fillRect(0, topY, canvasWidth, botY - topY);
    }

    // Horizontal octave lines.
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    for (let p = Math.ceil(frame.bottom / 12) * 12; p <= frame.top; p += 12) {
      const y = Math.round(pitchToY(p, frame.top, PX_PER_SEMI)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(canvasWidth, y);
      ctx.stroke();
    }

    // Vertical grid: snap sublines < beats < barlines (with bar numbers).
    const totalBeats = Math.ceil(canvasWidth / pxPerSec / beatS) + 1;
    if (snapStep) {
      const perBeat = Math.max(2, Math.round(beatS / snapStep));
      ctx.strokeStyle = '#f8fafc';
      for (let b = 0; b <= totalBeats; b++) {
        for (let s = 1; s < perBeat; s++) {
          const x = Math.round(timeToPx((b + s / perBeat) * beatS, pxPerSec)) + 0.5;
          if (x > canvasWidth) break;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, ROLL_HEIGHT);
          ctx.stroke();
        }
      }
    }
    for (let b = 0; b <= totalBeats; b++) {
      const x = Math.round(timeToPx(b * beatS, pxPerSec)) + 0.5;
      if (x > canvasWidth) break;
      const isBar = b % beatsPerBar === 0;
      ctx.strokeStyle = isBar ? '#cbd5e1' : '#f1f5f9';
      ctx.lineWidth = isBar ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, ROLL_HEIGHT);
      ctx.stroke();
      if (isBar) {
        ctx.fillStyle = '#94a3b8';
        ctx.font = '10px sans-serif';
        ctx.fillText(String(b / beatsPerBar + 1), x + 3, 11);
      }
    }

    // Notes.
    for (const n of working) {
      const x = timeToPx(n.start_s, pxPerSec);
      const y = pitchToY(n.pitch, frame.top, PX_PER_SEMI);
      const w = Math.max(4, (n.end_s - n.start_s) * pxPerSec);
      const selected = selectedIds.has(n.id);
      const outOfRange =
        activeMeta?.instrument === 'guitar' &&
        (n.pitch < GUITAR_MIN_PITCH || n.pitch > GUITAR_MAX_PITCH);
      if (selected) {
        ctx.fillStyle = '#4f46e5';
      } else if (outOfRange) {
        ctx.fillStyle = '#f87171';
      } else {
        ctx.fillStyle = `rgba(99, 102, 241, ${(0.35 + (0.4 * n.velocity) / 127).toFixed(3)})`;
      }
      ctx.fillRect(x, y + 1, w, PX_PER_SEMI - 2);
      if (selected) {
        ctx.strokeStyle = '#312e81';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 1.5, w - 1, PX_PER_SEMI - 3);
      }
    }

    // Live selection box.
    if (selectBox) {
      ctx.strokeStyle = '#6366f1';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(
        Math.min(selectBox.x0, selectBox.x1) + 0.5,
        Math.min(selectBox.y0, selectBox.y1) + 0.5,
        Math.abs(selectBox.x1 - selectBox.x0),
        Math.abs(selectBox.y1 - selectBox.y0),
      );
      ctx.setLineDash([]);
    }

    // Left gutter: semitone rows, octave lines, C labels, open strings.
    const gctx = prepareCanvas(gutter, GUTTER_WIDTH, ROLL_HEIGHT);
    if (gctx) {
      gctx.fillStyle = '#f8fafc';
      gctx.fillRect(0, 0, GUTTER_WIDTH, ROLL_HEIGHT);
      for (let p = frame.bottom; p <= frame.top; p++) {
        const y = pitchToY(p, frame.top, PX_PER_SEMI);
        const isC = p % 12 === 0;
        const isOpen =
          activeMeta?.instrument === 'guitar' &&
          OPEN_STRING_PITCHES.includes(p);
        gctx.fillStyle = isC ? '#eef2f7' : isOpen ? '#e0e7ff' : '#ffffff';
        gctx.fillRect(0, y, GUTTER_WIDTH, PX_PER_SEMI);
        if (isC) {
          gctx.strokeStyle = '#cbd5e1';
          gctx.beginPath();
          gctx.moveTo(0, y + PX_PER_SEMI + 0.5);
          gctx.lineTo(GUTTER_WIDTH, y + PX_PER_SEMI + 0.5);
          gctx.stroke();
          gctx.fillStyle = '#475569';
          gctx.font = '9px sans-serif';
          gctx.fillText(pitchName(p), 3, y + PX_PER_SEMI - 4);
        } else if (isOpen) {
          gctx.fillStyle = '#4f46e5';
          gctx.font = '9px sans-serif';
          gctx.fillText('open', 3, y + PX_PER_SEMI - 4);
        }
      }
      gctx.strokeStyle = '#e2e8f0';
      gctx.beginPath();
      gctx.moveTo(GUTTER_WIDTH - 0.5, 0);
      gctx.lineTo(GUTTER_WIDTH - 0.5, ROLL_HEIGHT);
      gctx.stroke();
    }

    // Velocity lane.
    const vctx = prepareCanvas(velocity, canvasWidth, VELOCITY_HEIGHT);
    if (vctx) {
      vctx.fillStyle = '#ffffff';
      vctx.fillRect(0, 0, canvasWidth, VELOCITY_HEIGHT);
      vctx.fillStyle = '#94a3b8';
      vctx.font = '10px sans-serif';
      vctx.fillText('Velocity', 4, 12);
      vctx.strokeStyle = '#e2e8f0';
      vctx.beginPath();
      vctx.moveTo(0, VELOCITY_HEIGHT - 0.5);
      vctx.lineTo(canvasWidth, VELOCITY_HEIGHT - 0.5);
      vctx.stroke();
      for (const n of working) {
        const x = timeToPx(n.start_s, pxPerSec);
        const w = Math.max(4, (n.end_s - n.start_s) * pxPerSec);
        const h = Math.max(2, ((VELOCITY_HEIGHT - 12) * n.velocity) / 127);
        vctx.fillStyle = selectedIds.has(n.id)
          ? '#4f46e5'
          : 'rgba(99, 102, 241, 0.45)';
        vctx.fillRect(x, VELOCITY_HEIGHT - h - 3, w, h);
      }
    }
  }, [
    canvasWidth,
    working,
    selectedIds,
    frameState,
    snap,
    pxPerSec,
    tempo,
    beatsPerBar,
    selectBox,
    activeMeta,
  ]);

  useEffect(() => {
    const raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [draw]);

  // --- draft auto-save (own key; never touches score-ai:draft:v1) -----------

  useEffect(() => {
    if (!activeMeta) return;
    if (notesEqual(working, base)) {
      clearPianoRollDraft();
      return;
    }
    const timer = window.setTimeout(() => {
      writePianoRollDraft({
        v: DRAFT_SCHEMA_VERSION,
        base,
        notes: working,
        meta: activeMeta,
        savedAt: Date.now(),
      });
    }, DRAFT_SAVE_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [working, base, activeMeta]);

  // --- undo / redo ------------------------------------------------------------

  const pushUndoSnapshot = useCallback(() => {
    undoRef.current.push(cloneNotes(workingRef.current));
    setUndoInfo({
      undo: undoRef.current.canUndo,
      redo: undoRef.current.canRedo,
    });
  }, []);

  const undo = useCallback(() => {
    const restored = undoRef.current.undo(workingRef.current);
    if (restored) {
      setWorking(restored);
      setSelectedIds(new Set());
    }
    setUndoInfo({
      undo: undoRef.current.canUndo,
      redo: undoRef.current.canRedo,
    });
  }, []);

  const redo = useCallback(() => {
    const restored = undoRef.current.redo(workingRef.current);
    if (restored) {
      setWorking(restored);
      setSelectedIds(new Set());
    }
    setUndoInfo({
      undo: undoRef.current.canUndo,
      redo: undoRef.current.canRedo,
    });
  }, []);

  // --- roll canvas gestures (pointer capture, cleanly released) ---------------
  // Pointer capture keeps move/up events flowing to the canvas even when the
  // cursor leaves it mid-drag, and pointercancel (e.g. touch interruption)
  // ends the gesture exactly like pointerup.

  const activePointerIdRef = useRef<number | null>(null);

  const captureGesture = (canvas: HTMLCanvasElement, pointerId: number) => {
    activePointerIdRef.current = pointerId;
    try {
      canvas.setPointerCapture(pointerId);
    } catch {
      /* pointer already inactive: gesture still tracked via the ref */
    }
  };

  const releaseGesture = (canvas: HTMLCanvasElement, pointerId: number) => {
    if (activePointerIdRef.current !== pointerId) return;
    activePointerIdRef.current = null;
    try {
      canvas.releasePointerCapture(pointerId);
    } catch {
      /* capture already lost */
    }
  };

  const handleRollPointerDown = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    if (!activeMeta) return;
    sectionRef.current?.focus();
    const canvas = rollCanvasRef.current;
    if (!canvas) return;
    const { x, y } = localPoint(canvas, event);
    const hit = noteAt(workingRef.current, x, y, pxPerSec, frameRef.current);

    if (hit) {
      const noteEndX = timeToPx(hit.end_s, pxPerSec);
      if (x >= noteEndX - RESIZE_EDGE_PX) {
        // Drag the right edge to resize the duration.
        pushUndoSnapshot();
        if (!selectedIds.has(hit.id)) setSelectedIds(new Set([hit.id]));
        gestureRef.current = {
          kind: 'resize',
          id: hit.id,
          end_s: hit.end_s,
          x0: event.clientX,
        };
      } else if (event.shiftKey) {
        // Shift-click toggles membership without starting a drag.
        const next = new Set(selectedIds);
        if (next.has(hit.id)) next.delete(hit.id);
        else next.add(hit.id);
        setSelectedIds(next);
        return;
      } else {
        if (!selectedIds.has(hit.id)) setSelectedIds(new Set([hit.id]));
        pushUndoSnapshot();
        const ids = selectedIds.has(hit.id) ? selectedIds : new Set([hit.id]);
        const origins = new Map<string, MoveOrigin>();
        for (const n of workingRef.current) {
          if (ids.has(n.id)) {
            origins.set(n.id, {
              start_s: n.start_s,
              end_s: n.end_s,
              pitch: n.pitch,
            });
          }
        }
        gestureRef.current = {
          kind: 'move',
          origins,
          x0: event.clientX,
          y0: event.clientY,
        };
        playPreview(hit.pitch);
      }
    } else {
      if (!event.shiftKey) setSelectedIds(new Set());
      gestureRef.current = { kind: 'select', x0: x, y0: y, x1: x, y1: y };
    }
    captureGesture(canvas, event.pointerId);
  };

  const handleRollPointerMove = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    const canvas = rollCanvasRef.current;
    if (!canvas) return;
    if (activePointerIdRef.current !== event.pointerId) return;
    const gesture = gestureRef.current;
    if (!gesture) return;
    if (gesture.kind === 'move') {
      const dt = (event.clientX - gesture.x0) / pxPerSec;
      const dPitch = Math.round((gesture.y0 - event.clientY) / PX_PER_SEMI);
      setWorking(
        workingRef.current.map((n) => {
          const origin = gesture.origins.get(n.id);
          if (!origin) return n;
          const duration = origin.end_s - origin.start_s;
          const start = Math.max(
            0,
            snapTime(origin.start_s + dt, snap, tempo),
          );
          return {
            ...n,
            start_s: start,
            end_s: start + duration,
            pitch: clamp(origin.pitch + dPitch, 0, 127),
          };
        }),
      );
    } else if (gesture.kind === 'resize') {
      const dt = (event.clientX - gesture.x0) / pxPerSec;
      setWorking(
        workingRef.current.map((n) =>
          n.id !== gesture.id
            ? n
            : {
                ...n,
                end_s: Math.max(
                  snapTime(gesture.end_s + dt, snap, tempo),
                  n.start_s + MIN_NOTE_DURATION_S,
                ),
              },
        ),
      );
    } else if (gesture.kind === 'select') {
      const p = localPoint(canvas, event);
      gesture.x1 = p.x;
      gesture.y1 = p.y;
      setSelectBox({
        x0: gesture.x0,
        y0: gesture.y0,
        x1: gesture.x1,
        y1: gesture.y1,
      });
    }
  };

  /** Commit the finished gesture (box selection) and release the capture. */
  const finishRollGesture = (canvas: HTMLCanvasElement, pointerId: number) => {
    releaseGesture(canvas, pointerId);
    const gesture = gestureRef.current;
    gestureRef.current = null;
    if (gesture?.kind === 'select') {
      const x0 = Math.min(gesture.x0, gesture.x1);
      const x1 = Math.max(gesture.x0, gesture.x1);
      const y0 = Math.min(gesture.y0, gesture.y1);
      const y1 = Math.max(gesture.y0, gesture.y1);
      if (x1 - x0 > 3 || y1 - y0 > 3) {
        const hits = new Set<string>();
        for (const n of workingRef.current) {
          const nx = timeToPx(n.start_s, pxPerSec);
          const ny = pitchToY(n.pitch, frameRef.current.top, PX_PER_SEMI);
          const w = Math.max(4, (n.end_s - n.start_s) * pxPerSec);
          if (nx <= x1 && nx + w >= x0 && ny <= y1 && ny + PX_PER_SEMI >= y0) {
            hits.add(n.id);
          }
        }
        setSelectedIds((prev) => {
          const next = new Set(prev);
          for (const id of hits) next.add(id);
          return next;
        });
      }
      setSelectBox(null);
    }
  };

  const handleRollPointerUp = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    const canvas = rollCanvasRef.current;
    if (!canvas) return;
    if (activePointerIdRef.current !== event.pointerId) return;
    finishRollGesture(canvas, event.pointerId);
  };

  const handleRollDoubleClick = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    if (!activeMeta) return;
    const canvas = rollCanvasRef.current;
    if (!canvas) return;
    const { x, y } = localPoint(canvas, event);
    if (noteAt(workingRef.current, x, y, pxPerSec, frameRef.current)) return;
    const t = snapTime(x / pxPerSec, snap, tempo);
    const pitch = clamp(yToPitch(y, frameRef.current.top, PX_PER_SEMI), 0, 127);
    const step = snapStepSeconds(snap, tempo) ?? 60 / tempo / 4;
    const note: RollNote = {
      id: nextNoteId(workingRef.current),
      pitch,
      start_s: t,
      end_s: t + Math.max(step, MIN_NOTE_DURATION_S),
      velocity: 80,
    };
    pushUndoSnapshot();
    setWorking([...workingRef.current, note]);
    setSelectedIds(new Set([note.id]));
    playPreview(pitch);
  };

  // --- velocity lane (pointer capture) -------------------------------------------

  const handleVelocityPointerDown = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    if (!activeMeta) return;
    sectionRef.current?.focus();
    const canvas = velocityCanvasRef.current;
    if (!canvas) return;
    const { x } = localPoint(canvas, event);
    let target: RollNote | null = null;
    for (let i = workingRef.current.length - 1; i >= 0; i--) {
      const n = workingRef.current[i];
      const nx = timeToPx(n.start_s, pxPerSec);
      const w = Math.max(4, (n.end_s - n.start_s) * pxPerSec);
      if (x >= nx - 2 && x <= nx + w) {
        target = n;
        break;
      }
    }
    if (!target) return;
    const id = target.id;
    pushUndoSnapshot();
    setSelectedIds(new Set([id]));
    captureGesture(canvas, event.pointerId);
    const applyVelocity = (ev: ReactPointerEvent<HTMLCanvasElement>) => {
      if (activePointerIdRef.current !== ev.pointerId) return;
      const p = localPoint(canvas, ev);
      const velocity = clamp(
        Math.round((1 - p.y / VELOCITY_HEIGHT) * 127),
        1,
        127,
      );
      setWorking(
        workingRef.current.map((n) => (n.id === id ? { ...n, velocity } : n)),
      );
    };
    applyVelocity(event);
    // Pointer-captured move/up: the drag continues outside the canvas and
    // ends cleanly on pointerup/pointercancel.
    const finish = (ev: ReactPointerEvent<HTMLCanvasElement>) => {
      if (activePointerIdRef.current !== ev.pointerId) return;
      releaseGesture(canvas, ev.pointerId);
    };
    handleVelocityMoveRef.current = applyVelocity;
    handleVelocityEndRef.current = finish;
  };

  // Latest velocity-gesture handlers, swapped in on each pointerdown (the
  // canvas keeps stable React props while the closure captures the target).
  const handleVelocityMoveRef = useRef<
    (ev: ReactPointerEvent<HTMLCanvasElement>) => void
  >(() => {});
  const handleVelocityEndRef = useRef<
    (ev: ReactPointerEvent<HTMLCanvasElement>) => void
  >(() => {});

  const handleVelocityPointerMove = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    handleVelocityMoveRef.current(event);
  };

  const handleVelocityPointerEnd = (
    event: ReactPointerEvent<HTMLCanvasElement>,
  ) => {
    handleVelocityEndRef.current(event);
  };

  // --- keyboard ------------------------------------------------------------------

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLElement>) => {
    if (!activeMeta) return;
    // Never hijack Delete/Backspace/undo while focus is inside a form
    // control (the Snap select now, or any future input/textarea).
    const target = event.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === 'INPUT' ||
        target.tagName === 'SELECT' ||
        target.tagName === 'TEXTAREA' ||
        target.isContentEditable)
    ) {
      return;
    }
    const key = event.key.toLowerCase();
    const mod = event.ctrlKey || event.metaKey;
    if (key === 'delete' || key === 'backspace') {
      if (selectedIds.size === 0) return;
      event.preventDefault();
      pushUndoSnapshot();
      setWorking(workingRef.current.filter((n) => !selectedIds.has(n.id)));
      setSelectedIds(new Set());
    } else if (mod && key === 'z') {
      event.preventDefault();
      if (event.shiftKey) redo();
      else undo();
    } else if (mod && key === 'y') {
      event.preventDefault();
      redo();
    } else if (key === 'escape') {
      setSelectedIds(new Set());
    }
  };

  // --- apply / discard / export ---------------------------------------------------

  const handleApply = async () => {
    if (applying) return;
    setApplying(true);
    setLocalError(null);
    try {
      const ok = await onApply(workingRef.current);
      if (ok) {
        setBase(cloneNotes(workingRef.current));
        undoRef.current.clear();
        setUndoInfo({ undo: false, redo: false });
        setRestoredAt(null);
        clearPianoRollDraft();
      }
    } finally {
      setApplying(false);
    }
  };

  const handleDiscard = () => {
    setWorking(cloneNotes(base));
    setSelectedIds(new Set());
    undoRef.current.clear();
    setUndoInfo({ undo: false, redo: false });
    setRestoredAt(null);
    clearPianoRollDraft();
  };

  const handleDownloadMidi = async () => {
    if (!activeMeta || downloadingMidi) return;
    setDownloadingMidi(true);
    setLocalError(null);
    try {
      const blob = await exportNotesToMidi({
        title: activeMeta.title,
        tempo_bpm: activeMeta.tempo_bpm,
        instrument: activeMeta.instrument,
        notes: workingRef.current,
      });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      const stem = activeMeta.title.replace(/[^\w\u4e00-\u9fa5-]+/g, '_');
      anchor.download = `${stem || 'score'}.mid`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setLocalError(
        err instanceof Error ? err.message : 'MIDI export failed.',
      );
    } finally {
      setDownloadingMidi(false);
    }
  };

  const zoomBy = (factor: number) => {
    setPxPerSec((v) => clamp(Math.round(v * factor), MIN_PX_PER_SEC, MAX_PX_PER_SEC));
  };

  const fitToWidth = () => {
    setPxPerSec(
      clamp(
        Math.round((containerWidth - GUTTER_WIDTH) / durationS),
        MIN_PX_PER_SEC,
        MAX_PX_PER_SEC,
      ),
    );
  };

  const dirty = !notesEqual(working, base);
  const formatTime = (ts: number): string => {
    try {
      return new Date(ts).toLocaleString();
    } catch {
      return 'earlier';
    }
  };

  return (
    <section
      ref={sectionRef}
      tabIndex={0}
      onKeyDown={handleKeyDown}
      className="rounded-xl border border-slate-200 bg-white shadow-sm focus:outline-none"
    >
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Piano Roll
          </span>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
            {working.length} notes
          </span>
          {activeMeta && (
            <span className="text-xs text-slate-400">
              {activeMeta.tempo_bpm} BPM · {activeMeta.time_signature} ·{' '}
              {activeMeta.instrument}
            </span>
          )}
          {dirty && (
            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
              Unapplied edits
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-slate-600">
            <span>Snap</span>
            <select
              value={snap}
              onChange={(e) => setSnap(e.target.value as SnapMode)}
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
            >
              {SNAP_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option === 'off' ? 'Off' : option}
                </option>
              ))}
            </select>
          </label>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => zoomBy(0.75)}
              title="Zoom out"
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              −
            </button>
            <button
              type="button"
              onClick={fitToWidth}
              title="Fit the whole song to the window width"
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              Fit
            </button>
            <button
              type="button"
              onClick={() => zoomBy(1.33)}
              title="Zoom in"
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              +
            </button>
          </div>
          <button
            type="button"
            onClick={undo}
            disabled={!undoInfo.undo}
            title="Undo (Ctrl+Z)"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Undo
          </button>
          <button
            type="button"
            onClick={redo}
            disabled={!undoInfo.redo}
            title="Redo (Ctrl+Shift+Z)"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Redo
          </button>
          <button
            type="button"
            onClick={() => void handleDownloadMidi()}
            disabled={downloadingMidi || working.length === 0}
            title="Download a velocity-preserving .mid of the edited notes (unlike alphaTab's export, dynamics are kept)"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {downloadingMidi ? 'Exporting...' : 'Download .mid'}
          </button>
          <button
            type="button"
            onClick={handleDiscard}
            disabled={!dirty}
            title="Reset to the transcribed notes"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Discard edits
          </button>
          <button
            type="button"
            onClick={() => void handleApply()}
            disabled={applying || !activeMeta}
            className="rounded-md bg-indigo-600 px-3 py-1 text-xs font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {applying ? 'Applying...' : 'Apply to Score'}
          </button>
        </div>
      </div>

      {restoredAt !== null && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-800">
          Restored unsaved piano-roll edits saved {formatTime(restoredAt)}. Use
          Discard edits to go back to the base notes, or Apply to Score to
          regenerate the tab.
        </div>
      )}

      {localError && (
        <div className="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-700">
          {localError}
        </div>
      )}

      {/* Roll: fixed left gutter + horizontally scrolling canvases */}
      <div className="flex">
        <canvas
          ref={gutterCanvasRef}
          className="block shrink-0 border-r border-slate-200"
        />
        <div ref={scrollContainerRef} className="flex-1 overflow-x-auto">
          <canvas
            ref={rollCanvasRef}
            onPointerDown={handleRollPointerDown}
            onPointerMove={handleRollPointerMove}
            onPointerUp={handleRollPointerUp}
            onPointerCancel={handleRollPointerUp}
            onDoubleClick={handleRollDoubleClick}
            className="block cursor-crosshair select-none"
          />
          <canvas
            ref={velocityCanvasRef}
            onPointerDown={handleVelocityPointerDown}
            onPointerMove={handleVelocityPointerMove}
            onPointerUp={handleVelocityPointerEnd}
            onPointerCancel={handleVelocityPointerEnd}
            title="Velocity lane — drag a bar to set that note's dynamics (1–127). Velocities are preserved in the .mid export and influence melody extraction, but alphaTex playback has no dynamics."
            className="block cursor-ns-resize border-t border-slate-200 select-none"
          />
        </div>
      </div>

      <p className="border-t border-slate-200 px-4 py-2 text-xs text-slate-500">
        Double-click empty grid to add a note · drag a note to move time/pitch ·
        drag its right edge to resize · drag-box or Shift-click to multi-select
        · Delete/Backspace removes selected notes · Ctrl+Z / Ctrl+Shift+Z undo
        and redo. The shaded band is the playable guitar range (E2–E6); red
        notes fall outside it.
      </p>
      <details className="border-t border-slate-200 px-4 py-2 text-xs text-slate-500">
        <summary className="cursor-pointer font-medium text-slate-600">
          Good to know
        </summary>
        <ul className="mt-1 list-inside list-disc space-y-0.5">
          <li>
            Velocity edits do <strong>not</strong> change alphaTab playback
            volume (alphaTex encodes no dynamics) — use{' '}
            <em>Download .mid</em> to keep and hear them.
          </li>
          <li>
            Pitches shown are the raw transcribed pitches, before any capo.
          </li>
          {activeMeta?.mode === 'lead' && (
            <li>
              Lead mode: applying still enforces a single-note melody line
              (only one note survives per grid slot).
            </li>
          )}
          <li>
            Overlapping same-pitch notes become re-struck or collapse onto one
            note when the score is regenerated (quantization).
          </li>
        </ul>
      </details>
    </section>
  );
}


