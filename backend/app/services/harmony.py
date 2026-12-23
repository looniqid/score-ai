"""Lightweight key & local chord inference for the v3.2 arrangement stage.

Pure Python / stdlib only (no numpy, no music21, no LLM calls -- the
zero-new-dependencies constraint). The ``arrangement="playable"`` mode of
``midi_to_alphatex`` uses this module to decide which simultaneous notes
are chord tones, which voice is the melody vs the bass, and whether a
carried tie is consonant against freshly struck material.

Two independent estimators:

* :func:`estimate_key` -- Krumhansl-Schmuckler major/minor key estimation
  over a duration-weighted pitch-class histogram, with an explicit
  confidence score and a graceful ``None`` fallback when the input has too
  few notes / pitch classes to define a tonality (all downstream logic
  then degrades to interval-only dissonance rules).
* :func:`build_harmony` -- beat/half-beat level chord template matching
  (maj, min, dom7, maj7, min7, sus2, sus4, dim) weighted by note duration,
  beat strength, and the bass pitch class, with hysteresis so passing
  melody tones cannot flip the chord label (see
  :func:`_infer_chord_spans`).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

# Krumhansl-Schmuckler key profiles (pitch-class salience, C-based).
_KK_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KK_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

# Local chord templates: pitch-class offsets above the root with musical
# member weights (the root, 3rd, and 7th define the harmony; the 5th is the
# weakest member). Non-chord tones get zero weight, which is what makes
# passing melody tones unable to flip a template on their own.
_CHORD_TEMPLATES: dict[str, tuple[tuple[int, float], ...]] = {
    "maj": ((0, 1.0), (4, 0.8), (7, 0.6)),
    "min": ((0, 1.0), (3, 0.8), (7, 0.6)),
    "dom7": ((0, 1.0), (4, 0.8), (7, 0.6), (10, 0.8)),
    "maj7": ((0, 1.0), (4, 0.8), (7, 0.6), (11, 0.8)),
    "min7": ((0, 1.0), (3, 0.8), (7, 0.6), (10, 0.8)),
    "sus2": ((0, 1.0), (2, 0.5), (7, 0.6)),
    "sus4": ((0, 1.0), (5, 0.6), (7, 0.6)),
    "dim": ((0, 1.0), (3, 0.8), (6, 0.6)),
}

# Diatonic scale pitch classes (intervals above the tonic).
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)

# Key estimation fallback thresholds: below these the tonality is too
# underdetermined to steer arrangement decisions, and every consumer must
# degrade gracefully to interval-only rules.
_MIN_KEY_NOTES = 24
_MIN_KEY_PITCH_CLASSES = 5
_MIN_KEY_CONFIDENCE = 0.5

# Chord-change hysteresis: a challenger template must beat the incumbent's
# score on the same window by this factor before the label may switch.
_SWITCH_MARGIN = 1.15

# Complexity tie-break: 4-note templates (dom7/maj7/min7) are penalized by
# this fraction of the window's total weight per extra member, so a 7th
# only wins when it is actually sounding with meaningful weight -- a plain
# triad (maj/min) otherwise stays the label and m2 pairs like B/C are not
# falsely read as "chord-internal" when no 7th supports them.
_COMPLEXITY_PENALTY = 0.02

# Chord inference needs at least this many events (onset clusters) to say
# anything useful; a single isolated onset cannot define harmony.
_MIN_CHORD_EVENTS = 2


@dataclass(frozen=True)
class KeyEstimate:
    """Krumhansl-Schmuckler key estimate.

    ``tonic_pc``/``mode`` are ``None`` when the input was too sparse (fewer
    than ``_MIN_KEY_NOTES`` notes, fewer than ``_MIN_KEY_PITCH_CLASSES``
    distinct pitch classes) or the best correlation was below
    ``_MIN_KEY_CONFIDENCE``; ``confidence`` always reports the best Pearson
    correlation achieved (0.0 on fallback).
    """

    tonic_pc: int | None
    mode: str | None  # "major" / "minor" / None
    confidence: float


@dataclass(frozen=True)
class ChordSpan:
    """One contiguous run of the same inferred local chord.

    ``start``/``end`` are grid units (end exclusive); ``root_pc`` and
    ``quality`` are ``None`` for rest gaps; ``pcs`` is the chord's
    pitch-class set.
    """

    start: int
    end: int
    root_pc: int | None
    quality: str | None
    pcs: frozenset[int]


@dataclass
class HarmonyInfo:
    """Key + local chord context for the playable arrangement stage."""

    key: KeyEstimate
    chord_spans: list[ChordSpan]
    window: int  # grid units per chord-analysis window (half a beat)

    def chord_at(self, unit: int) -> ChordSpan | None:
        """Chord span covering ``unit`` (``None`` for gaps/unknown)."""
        starts = [s.start for s in self.chord_spans]
        idx = bisect.bisect_right(starts, unit) - 1
        if idx < 0:
            return None
        span = self.chord_spans[idx]
        if unit < span.end:
            return span
        return None


# --- interval helpers (shared by the converter's dissonance rules) ----------


def interval_class(a: int, b: int) -> int:
    """Semitone interval class (0-6) between two MIDI pitches."""
    d = abs(a - b) % 12
    return d if d <= 6 else 12 - d


def is_minor_second(a: int, b: int) -> bool:
    """m2 or compound m9 (e.g. B3 vs C5) -- the "mud" family."""
    return interval_class(a, b) == 1


def is_tritone(a: int, b: int) -> bool:
    return interval_class(a, b) == 6


def diatonic_pcs(key: KeyEstimate) -> frozenset[int] | None:
    """Scale pitch classes of the estimated key (``None`` when unknown)."""
    if key.tonic_pc is None or key.mode is None:
        return None
    steps = _MAJOR_SCALE if key.mode == "major" else _MINOR_SCALE
    return frozenset((key.tonic_pc + step) % 12 for step in steps)


# --- key estimation ------------------------------------------------------------


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation of two equal-length sequences (0.0 when flat)."""
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)


def estimate_key(notes: Iterable[object]) -> KeyEstimate:
    """Krumhansl-Schmuckler key estimation over duration-weighted pcs.

    ``notes`` are any objects with ``start``/``end``/``pitch``/``velocity``
    (``_RawNote`` or ``TranscribedNote``). The pitch-class histogram is
    weighted by duration (velocity blended 80/20) so long structural tones
    dominate over ornaments. Returns ``KeyEstimate(None, None, best_r)``
    when the input is too sparse or ambiguous.
    """
    note_list = list(notes)
    histogram = [0.0] * 12
    distinct: set[int] = set()
    for note in note_list:
        pitch = int(getattr(note, "pitch"))
        duration = max(0.0, float(note.end) - float(note.start))
        velocity = float(getattr(note, "velocity", 64.0))
        histogram[pitch % 12] += max(0.05, duration) * (0.8 + 0.2 * velocity / 127.0)
        distinct.add(pitch % 12)
    if len(note_list) < _MIN_KEY_NOTES or len(distinct) < _MIN_KEY_PITCH_CLASSES:
        return KeyEstimate(None, None, 0.0)

    best = (-2.0, None, None)
    for tonic in range(12):
        for mode, profile in (("major", _KK_MAJOR), ("minor", _KK_MINOR)):
            rotated = [profile[(pc - tonic) % 12] for pc in range(12)]
            r = _pearson(histogram, rotated)
            if r > best[0]:
                best = (r, tonic, mode)
    confidence, tonic, mode = best
    if confidence < _MIN_KEY_CONFIDENCE:
        return KeyEstimate(None, None, confidence)
    return KeyEstimate(tonic, mode, confidence)



# --- local chord inference ------------------------------------------------------


def _beat_strength(unit: int, grid: int) -> float:
    """Metrical strength of a grid unit (1.0 = strong beat, 0.3 = 16th)."""
    if grid <= 0:
        return 1.0
    sub = unit % grid
    if sub == 0:
        return 1.0 if (unit // grid) % 2 == 0 else 0.7
    if sub * 2 == grid:
        return 0.5
    return 0.3


def _template_score(
    sounding: Sequence[tuple[int, float]],
    total_weight: float,
    lowest_pc: int,
    root: int,
    quality: str,
) -> float:
    """Score a template (root + quality) against one window's notes.

    Includes the complexity tie-break: each template member beyond the
    triad (the 7th in dom7/maj7/min7) costs ``_COMPLEXITY_PENALTY`` of the
    window's total weight, so simple triads (maj/min) win unless the 7th
    is clearly sounding.
    """
    template = _CHORD_TEMPLATES[quality]
    member_weights = dict(template)
    score = 0.0
    for pitch, weight in sounding:
        score += member_weights.get((pitch - root) % 12, 0.0) * weight
    if lowest_pc == root:
        score += 0.5 * total_weight  # root in the bass
    elif lowest_pc in {offset for offset, _ in template}:
        score += 0.25 * total_weight  # valid inversion anchor
    score -= _COMPLEXITY_PENALTY * total_weight * (len(template) - 3)
    return score


def _infer_chord_spans(events: Sequence[object], grid: int) -> list[ChordSpan]:
    """Infer local chords on half-beat windows over quantized events.

    ``events`` are ``_Event`` objects (``start`` grid units, ``notes`` with
    ``pitch``/``end``). Anti-jitter (why passing melody tones cannot flip
    the label):

    1. Duration + beat-strength weighting: a passing 16th melody tone
       contributes at most ~0.3 weight while sustained chord tones
       contribute several units, so it can never out-score the real
       harmony on its own.
    2. Hysteresis: the incumbent chord's score is recomputed on every new
       window and a challenger must beat it by the ``_SWITCH_MARGIN``
       factor before the label may change.
    3. Switch gates: a switch is additionally only allowed on windows with
       a bass-voice change or at least two new note onsets -- a single
       passing tone can never satisfy both the margin and the gates.

    Returns contiguous ``ChordSpan`` runs (rest gaps break spans).
    """
    event_list = list(events)
    if len(event_list) < _MIN_CHORD_EVENTS:
        return []
    window = max(1, grid // 2)
    first = int(event_list[0].start)
    last = 0
    for ev in event_list:
        for note in ev.notes:
            last = max(last, int(note.end))
    if last <= first:
        return []

    choices: list[tuple[int, tuple[int, str] | None]] = []
    prev_choice: tuple[int, str] | None = None
    prev_lowest_pc: int | None = None
    w = (first // window) * window
    while w < last:
        w_end = w + window
        sounding: list[tuple[int, float]] = []
        onsets: list[int] = []
        for ev in event_list:
            ev_start = int(ev.start)
            if ev_start >= w_end:
                break  # events are sorted by start
            for note in ev.notes:
                note_end = int(note.end)
                if note_end <= w:
                    continue
                overlap = min(note_end, w_end) - max(ev_start, w)
                if overlap <= 0:
                    continue
                sounding.append(
                    (int(note.pitch), overlap * _beat_strength(ev_start, grid))
                )
                if ev_start >= w:
                    onsets.append(int(note.pitch))
        choice: tuple[int, str] | None = None
        if sounding:
            total_weight = sum(weight for _p, weight in sounding)
            lowest_pc = min(p for p, _w in sounding) % 12
            best: tuple[float, int, str] | None = None
            for root in range(12):
                for quality in _CHORD_TEMPLATES:
                    score = _template_score(
                        sounding, total_weight, lowest_pc, root, quality
                    )
                    if best is None or score > best[0]:
                        best = (score, root, quality)
            if best is not None:
                # Sparse/low-confidence windows are "no clear chord": fewer
                # than two distinct sounding member pitch classes (a lone
                # held note, an arpeggio fragment) cannot define harmony,
                # so the label is None there and downstream chord-root
                # tie truncation is skipped instead of guessing.
                member_pcs = {
                    p % 12
                    for p, _w in sounding
                    if (p - best[1]) % 12
                    in {offset for offset, _ in _CHORD_TEMPLATES[best[2]]}
                }
                if len(member_pcs) < 2:
                    best = None
            if best is not None:
                if prev_choice is None:
                    choice = (best[1], best[2])
                elif (best[1], best[2]) == prev_choice:
                    choice = prev_choice
                else:
                    incumbent = _template_score(
                        sounding,
                        total_weight,
                        lowest_pc,
                        prev_choice[0],
                        prev_choice[1],
                    )
                    bass_changed = (
                        prev_lowest_pc is not None
                        and lowest_pc != prev_lowest_pc
                        and onsets
                    )
                    dense_onset = len(onsets) >= 2
                    margin_ok = best[0] >= incumbent * _SWITCH_MARGIN
                    if margin_ok and (bass_changed or dense_onset):
                        choice = (best[1], best[2])
                    else:
                        choice = prev_choice
            prev_lowest_pc = lowest_pc
        if choice is not None:
            prev_choice = choice
        choices.append((w, choice))
        w += window

    spans: list[ChordSpan] = []
    for w, choice in choices:
        if choice is None:
            continue
        if spans and spans[-1].end == w and (spans[-1].root_pc, spans[-1].quality) == choice:
            # Extend the contiguous run of the same chord.
            spans[-1] = ChordSpan(
                spans[-1].start, w + window, choice[0], choice[1], spans[-1].pcs
            )
        else:
            tpl = _CHORD_TEMPLATES[choice[1]]
            spans.append(
                ChordSpan(
                    w,
                    w + window,
                    choice[0],
                    choice[1],
                    frozenset((choice[0] + offset) % 12 for offset, _w in tpl),
                )
            )
    return spans


def infer_chord_from_pitches(pitches: Sequence[int]) -> ChordSpan | None:
    """Best template match for a set of simultaneous pitches (no timing).

    Used by the tie-truncation rules to judge a carried tie against the
    harmony the FRESHLY STRUCK notes form -- including the carried tie in
    the windowed inference would "legitimize" it as a chord tone (e.g. a
    sustained D#3 turns A3+A4 into "D#dim" and evades the tritone rule).
    Returns ``None`` for an empty pitch list.
    """
    if not pitches:
        return None
    sounding = [(int(p), 1.0) for p in pitches]
    total_weight = float(len(pitches))
    lowest_pc = min(int(p) for p in pitches) % 12
    best: tuple[float, int, str] | None = None
    for root in range(12):
        for quality in _CHORD_TEMPLATES:
            score = _template_score(sounding, total_weight, lowest_pc, root, quality)
            if best is None or score > best[0]:
                best = (score, root, quality)
    if best is None:
        return None
    tpl = _CHORD_TEMPLATES[best[2]]
    return ChordSpan(
        start=0,
        end=1,
        root_pc=best[1],
        quality=best[2],
        pcs=frozenset((best[1] + offset) % 12 for offset, _w in tpl),
    )


def build_harmony(key: KeyEstimate, events: Sequence[object], grid: int) -> HarmonyInfo:
    """Assemble the key estimate plus local chord spans for one score."""
    window = max(1, grid // 2)
    return HarmonyInfo(
        key=key, chord_spans=_infer_chord_spans(events, grid), window=window
    )

