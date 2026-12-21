/**
 * Zero-dependency Node tests for the pure piano-roll helpers
 * (frontend/src/utils/pianoRollMath.ts).
 *
 * Run with: npm run test:helpers
 * (compiles the single pure module with the existing typescript
 * devDependency, then runs node:test -- no new packages.)
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  GUITAR_MAX_PITCH,
  GUITAR_MIN_PITCH,
  UndoStack,
  clamp,
  framePitchRange,
  nextNoteId,
  notesEqual,
  pitchFrequency,
  pitchToY,
  snapStepSeconds,
  snapTime,
  timeToPx,
  yToPitch,
} from '../.tmp-helpers/pianoRollMath.js';

test('clamp keeps values inside bounds', () => {
  assert.equal(clamp(5, 0, 127), 5);
  assert.equal(clamp(-1, 0, 127), 0);
  assert.equal(clamp(200, 0, 127), 127);
});

test('snapStepSeconds derives the grid from the tempo', () => {
  assert.equal(snapStepSeconds('off', 120), null);
  assert.equal(snapStepSeconds('1/8', 120), 60 / 120 / 2); // 0.25 s
  assert.equal(snapStepSeconds('1/16', 120), 60 / 120 / 4); // 0.125 s
});

test('snapTime rounds onto the grid and never goes negative', () => {
  assert.equal(snapTime(0.26, '1/8', 120), 0.25);
  assert.equal(snapTime(0.30, '1/8', 120), 0.25);
  assert.equal(snapTime(0.40, '1/8', 120), 0.5);
  assert.equal(snapTime(0.05, 'off', 120), 0.05);
  assert.equal(snapTime(-1.0, '1/8', 120), 0);
});

test('pitchFrequency matches the A4 = 440 Hz convention', () => {
  assert.equal(pitchFrequency(69), 440);
  assert.ok(Math.abs(pitchFrequency(81) - 880) < 1e-9);
});

test('coordinate mapping round-trips x/time and y/pitch', () => {
  const pxPerSec = 120;
  assert.equal(timeToPx(1.5, pxPerSec), 180);
  const t = 0.731;
  const back = timeToPx(t, pxPerSec) / pxPerSec;
  assert.ok(Math.abs(back - t) < 1e-12);

  const top = 90;
  const pxPerSemi = 14;
  assert.equal(pitchToY(90, top, pxPerSemi), 0);
  assert.equal(pitchToY(89, top, pxPerSemi), pxPerSemi);
  for (const pitch of [40, 60, 88]) {
    const y = pitchToY(pitch, top, pxPerSemi);
    assert.equal(yToPitch(y, top, pxPerSemi), pitch);
  }
});

test('framePitchRange frames the actual note range with a minimum span', () => {
  const wide = framePitchRange([40, 88]);
  assert.equal(wide.bottom, GUITAR_MIN_PITCH - 2);
  assert.equal(wide.top, GUITAR_MAX_PITCH + 2);

  const narrow = framePitchRange([60, 62]);
  assert.ok(narrow.top - narrow.bottom >= 24);
  assert.ok(narrow.bottom <= 60 && narrow.top >= 62);

  const empty = framePitchRange([]);
  assert.ok(empty.top > GUITAR_MAX_PITCH);
  assert.ok(empty.bottom < GUITAR_MIN_PITCH);
});

const note = (id, pitch, start_s, end_s, velocity) => ({
  id,
  pitch,
  start_s,
  end_s,
  velocity,
});

test('notesEqual compares all fields in order', () => {
  const a = [note('n0', 60, 0, 0.5, 90)];
  assert.ok(notesEqual(a, [note('n0', 60, 0, 0.5, 90)]));
  assert.ok(!notesEqual(a, [note('n0', 61, 0, 0.5, 90)]));
  assert.ok(!notesEqual(a, [note('n1', 60, 0, 0.5, 90)]));
  assert.ok(!notesEqual(a, []));
  assert.ok(!notesEqual(a, [note('n0', 60, 0, 0.5, 91)]));
});

test('nextNoteId stays above every existing n<num> id', () => {
  assert.equal(nextNoteId([]), 'n1');
  assert.equal(nextNoteId([note('n0', 60, 0, 0.1, 1)]), 'n1');
  assert.equal(
    nextNoteId([
      note('n1', 60, 0, 0.1, 1),
      note('n12', 62, 0, 0.1, 1),
      note('weird', 64, 0, 0.1, 1),
    ]),
    'n13',
  );
});

test('UndoStack undo/redo shuttle states and clear resets', () => {
  const stack = new UndoStack();
  const a = [note('n0', 60, 0, 0.1, 1)];
  const b = [note('n0', 61, 0, 0.1, 1)];
  const c = [note('n0', 62, 0, 0.1, 1)];

  assert.equal(stack.undo(a), null);
  stack.push(a); // about to mutate to b
  assert.ok(notesEqual(stack.undo(b) ?? [], a));
  assert.ok(notesEqual(stack.redo(a) ?? [], b));
  stack.push(b); // about to mutate to c
  const restored = stack.undo(c);
  assert.ok(notesEqual(restored ?? [], b));
  stack.clear();
  assert.equal(stack.undo(c), null);
  assert.equal(stack.redo(c), null);
});

test('UndoStack is bounded', () => {
  const stack = new UndoStack(3);
  for (let i = 0; i < 10; i++) {
    stack.push([note(`n${i}`, 60, i, i + 0.5, 1)]);
  }
  let steps = 0;
  let current = [note('current', 60, 0, 1, 1)];
  while (stack.undo(current) !== null) steps += 1;
  assert.equal(steps, 3);
});
