/**
 * Pure piano-roll math helpers (v3.1) — no React, no DOM, unit-testable.
 *
 * Kept side-effect free so coordinate mapping, snap-to-grid, note framing,
 * and the undo stack can be checked independently of the canvas editor.
 */

/** One editable piano-roll note (seconds, MIDI pitch, MIDI velocity). */
export interface RollNote {
  id: string;
  pitch: number;
  start_s: number;
  end_s: number;
  velocity: number;
}

export type SnapMode = 'off' | '1/8' | '1/16';

/** Standard-tuning guitar range: E2 (MIDI 40) to E6 (MIDI 88). */
export const GUITAR_MIN_PITCH = 40;
export const GUITAR_MAX_PITCH = 88;

export function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

/** Grid step in seconds for a snap mode at the given tempo (null = off). */
export function snapStepSeconds(
  snap: SnapMode,
  tempoBpm: number,
): number | null {
  const beat = 60 / tempoBpm;
  if (snap === '1/8') return beat / 2;
  if (snap === '1/16') return beat / 4;
  return null;
}

/** Snap a time (seconds) onto the grid; never negative. */
export function snapTime(t: number, snap: SnapMode, tempoBpm: number): number {
  const step = snapStepSeconds(snap, tempoBpm);
  if (step == null || step <= 0) return Math.max(0, t);
  return Math.max(0, Math.round(t / step) * step);
}

/** Frequency (Hz) of a MIDI pitch for the Web Audio preview. */
export function pitchFrequency(pitch: number): number {
  return 440 * Math.pow(2, (pitch - 69) / 12);
}

/** Vertical framing: which pitches are visible (top is the HIGHEST pitch). */
export interface PitchFrame {
  top: number;
  bottom: number;
}

/**
 * Auto-frame the visible pitch range to the actual notes (± padding), with
 * a minimum span so short melodies do not zoom into giant rows.
 */
export function framePitchRange(
  pitches: number[],
  minSpan = 24,
  padding = 2,
): PitchFrame {
  if (pitches.length === 0) {
    return {
      top: GUITAR_MAX_PITCH + padding,
      bottom: GUITAR_MIN_PITCH - padding,
    };
  }
  let lo = Math.min(...pitches);
  let hi = Math.max(...pitches);
  if (hi - lo < minSpan) {
    const mid = (hi + lo) / 2;
    lo = Math.round(mid - minSpan / 2);
    hi = lo + minSpan;
  }
  return { top: hi + padding, bottom: lo - padding };
}

// --- coordinate mapping (x: time, y: pitch; top row = highest pitch) --------

export function timeToPx(t: number, pxPerSec: number): number {
  return t * pxPerSec;
}

export function pxToTime(x: number, pxPerSec: number): number {
  return pxPerSec > 0 ? x / pxPerSec : 0;
}

export function pitchToY(pitch: number, top: number, pxPerSemi: number): number {
  return (top - pitch) * pxPerSemi;
}

export function yToPitch(y: number, top: number, pxPerSemi: number): number {
  return Math.round(top - y / pxPerSemi);
}

/** Next stable note id ("n12") above every existing "n<num>" id. */
export function nextNoteId(existing: Iterable<RollNote>): string {
  let max = 0;
  for (const note of existing) {
    const match = /^n(\d+)$/.exec(note.id);
    if (match) max = Math.max(max, Number(match[1]));
  }
  return `n${max + 1}`;
}

export function cloneNotes(notes: readonly RollNote[]): RollNote[] {
  return notes.map((n) => ({ ...n }));
}

/** Deep-enough equality (order-sensitive) for dirty checks / draft writes. */
export function notesEqual(a: readonly RollNote[], b: readonly RollNote[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (
      x.id !== y.id ||
      x.pitch !== y.pitch ||
      x.start_s !== y.start_s ||
      x.end_s !== y.end_s ||
      x.velocity !== y.velocity
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Snapshot-based undo/redo stack over immutable note arrays: `push` records
 * the state BEFORE a mutation, `undo(current)` / `redo(current)` shuttle the
 * current state between the two sides and return the state to restore.
 * Bounded (`limit`) so long editing sessions cannot grow it unboundedly.
 */
export class UndoStack<T> {
  private past: T[] = [];
  private future: T[] = [];

  constructor(private readonly limit = 50) {}

  push(current: T): void {
    this.past.push(current);
    if (this.past.length > this.limit) this.past.shift();
    this.future = [];
  }

  undo(current: T): T | null {
    const prev = this.past.pop();
    if (prev === undefined) return null;
    this.future.push(current);
    return prev;
  }

  redo(current: T): T | null {
    const next = this.future.pop();
    if (next === undefined) return null;
    this.past.push(current);
    return next;
  }

  get canUndo(): boolean {
    return this.past.length > 0;
  }

  get canRedo(): boolean {
    return this.future.length > 0;
  }

  clear(): void {
    this.past = [];
    this.future = [];
  }
}
