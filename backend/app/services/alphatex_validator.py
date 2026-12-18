"""Deterministic validator for alphaTex output (alphaTab 1.9.x dialect).

The grammar enforced here mirrors the dialect accepted by the alphaTab 1.9.x
``AlphaTexParser`` / ``AlphaTexImporter`` (verified against the v1.9.0 sources)
and stays consistent with the mock score served by ``/api/mock-score``:

* Metadata tags start with a backslash: ``\\title "..."``, ``\\tempo 88``,
  ``\\ts 4 4``, ``\\tuning ...``, ``\\instrument 25``. An optional lone ``.``
  line separates the metadata block from the note data.
* Measures are separated by ``|``.
* Fretted (guitar) notes: ``fret.string.duration`` (e.g. ``3.2.4``). The
  string part is mandatory (alphaTab raises AT207 otherwise); the duration may
  be omitted and is then inherited from the previous beat (alphaTab starts
  with a quarter note as the default duration).
* Pitched (piano) notes: ``name+octave[.duration]`` (e.g. ``c4.4`` or
  ``f#3.8``); a scientific-pitch name where C4 == MIDI 60.
* Rests: ``r[.duration]``. Chords: ``(note note ...)[.duration]``.
* Ties (guitar only): ``-.string[.duration]``.
* Valid durations: ``-4, -2, 1, 2, 4, 8, 16, 32, 64, 128, 256``.
* Beat effects in braces are tolerated for forward compatibility; ``{d}`` and
  ``{dd}`` count as dotted / double-dotted durations when summing measures.
* Every measure must be exactly filled according to the ``\\ts`` header.

This module is intentionally free of any LLM/AI dependency: every alphaTex
string produced by the converter or modified by ``ilmu-glm-5.3-flash`` must
pass through it before reaching the frontend (AGENTS.md constraint 6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

VALID_DURATIONS = frozenset({-4, -2, 1, 2, 4, 8, 16, 32, 64, 128, 256})
DEFAULT_DURATION = 4
MIN_FRET = 0
MAX_FRET = 22
MIN_STRING = 1
MAX_STRING = 6
MAX_PROGRAM = 127
GUITAR_PROGRAMS = frozenset(range(24, 32))
DOT_MULTIPLIER = Fraction(3, 2)
DOUBLE_DOT_MULTIPLIER = Fraction(7, 4)

REQUIRED_META_TAGS = ("title", "tempo", "ts", "instrument")
KNOWN_META_TAGS = frozenset({
    "title", "subtitle", "artist", "album", "words", "music", "wordsandmusic",
    "copyright", "copyright2", "instructions", "notices", "tab",
    "systemslayout", "defaultsystemslayout", "showdynamics", "hidedynamics",
    "tuningdisplaymode", "multibarrest", "extendbarlines", "hideemptystaves",
    "tuning", "chord", "capo", "lyrics", "articulation", "displaytranspose",
    "transpose", "instrument", "staffdisplay", "track", "staff", "voice",
    "ts", "ro", "rc", "ae", "ks", "clef", "ottava", "tempo", "tf", "ac",
    "section", "jump", "ft", "simile", "barlineleft", "barlineright",
    "scale", "width", "sync", "accidentals", "spd", "sph", "spu", "db",
    "voicemode", "barnumberdisplay", "beaming", "barnumber", "bardisplay",
})

_META_LINE_RE = re.compile(r"^\\([A-Za-z][A-Za-z0-9]*)\s*(.*)$")
_TITLE_ARG_RE = re.compile(r'^"([^"]*)"$')
_TS_ARG_RE = re.compile(r"^(\d+)\s+(\d+)$")

_REST_RE = re.compile(r"^r(?:\.(-?\d+))?(?P<effect>\{[^{}]*\})?$")
_CHORD_RE = re.compile(r"^\((?P<notes>[^()]*)\)(?:\.(?P<dur>-?\d+))?(?P<effect>\{[^{}]*\})?$")
_TIE_RE = re.compile(r"^-(?:\.(?P<string>\d+))?(?:\.(?P<dur>-?\d+))?(?P<effect>\{[^{}]*\})?$")
_FRETTED_RE = re.compile(
    r"^(?P<fret>\d+)(?:\.(?P<string>\d+))?(?:\.(?P<dur>-?\d+))?(?P<effect>\{[^{}]*\})?$"
)
_PITCHED_RE = re.compile(
    r"^(?P<name>[a-gA-G][#b]?)(?P<octave>\d+)(?:\.(?P<dur>-?\d+))?(?P<effect>\{[^{}]*\})?$"
)
_FRETTED_INNER_RE = re.compile(r"^(\d+)\.(\d+)$")
_PITCHED_INNER_RE = re.compile(r"^([a-gA-G][#b]?)(\d+)$")
_TIE_INNER_RE = re.compile(r"^-(?:\.(\d+))?$")

_PITCH_VALUE = {
    "c": 0, "c#": 1, "d": 2, "d#": 3, "e": 4, "f": 5, "f#": 6,
    "g": 7, "g#": 8, "a": 9, "a#": 10, "b": 11,
}
_FLAT_TO_SHARP = {
    "cb": "b", "db": "c#", "eb": "d#", "fb": "e",
    "gb": "f#", "ab": "g#", "bb": "a#",
}
_VALID_DENOMINATORS = frozenset({1, 2, 4, 8, 16, 32, 64})


@dataclass
class ValidationResult:
    """Outcome of a deterministic alphaTex validation run."""

    valid: bool
    errors: list[str] = field(default_factory=list)

# __PART2__


def validate_alphatex(tex: str) -> ValidationResult:
    """Validate an alphaTex document deterministically.

    Returns a ``ValidationResult`` whose ``errors`` list contains human
    readable, line/measure-annotated messages suitable for feeding back to
    the LLM retry loop (Step 4).
    """
    errors: list[str] = []
    if not isinstance(tex, str) or not tex.strip():
        return ValidationResult(False, ["alphaTex source is empty."])

    lines = [
        (i + 1, stripped)
        for i, raw in enumerate(tex.splitlines())
        if (stripped := raw.strip())
    ]

    meta: dict[str, tuple[int, str]] = {}
    body_lines: list[tuple[int, str]] = []
    in_body = False

    for line_no, line in lines:
        if in_body:
            body_lines.append((line_no, line))
            continue
        if line == ".":
            in_body = True
            continue
        meta_match = _META_LINE_RE.match(line)
        if meta_match:
            _check_meta_line(meta_match.group(1).lower(), meta_match.group(2).strip(), line_no, meta, errors)
            continue
        in_body = True
        body_lines.append((line_no, line))

    for tag in REQUIRED_META_TAGS:
        if tag not in meta:
            errors.append(f"Missing required meta tag '\\{tag}'.")

    for line_no, line in body_lines:
        if line.startswith("\\"):
            tag = line.split()[0]
            errors.append(
                f"Line {line_no}: meta tag '{tag}' inside the note data; "
                "meta tags must appear before the '.' separator."
            )

    if not body_lines and not errors:
        errors.append("No note data found after the metadata block.")

    ts_num, ts_den = 4, 4
    if "ts" in meta:
        m = _TS_ARG_RE.match(meta["ts"][1])
        if not m:
            errors.append(
                f"Line {meta['ts'][0]}: invalid '\\ts' arguments "
                f"'{meta['ts'][1]}', expected e.g. '\\ts 4 4'."
            )
        else:
            ts_num, ts_den = int(m.group(1)), int(m.group(2))
            if not 1 <= ts_num <= 64:
                errors.append(
                    f"Line {meta['ts'][0]}: time signature numerator {ts_num} out of range 1-64."
                )
            if ts_den not in _VALID_DENOMINATORS:
                errors.append(
                    f"Line {meta['ts'][0]}: time signature denominator {ts_den} invalid, "
                    "expected one of 1, 2, 4, 8, 16, 32, 64."
                )
    if "tempo" in meta:
        tempo_arg = meta["tempo"][1]
        if not tempo_arg.isdigit() or not 1 <= int(tempo_arg) <= 999:
            errors.append(
                f"Line {meta['tempo'][0]}: invalid '\\tempo' value '{tempo_arg}', "
                "expected an integer between 1 and 999."
            )

    program: int | None = None
    if "instrument" in meta:
        program = _parse_program(meta["instrument"][1], meta["instrument"][0], errors)

    if body_lines:
        _validate_body(body_lines, ts_num, ts_den, program, errors)

    return ValidationResult(valid=not errors, errors=errors)

# __PART3__


def _check_meta_line(tag: str, args: str, line_no: int, meta: dict, errors: list[str]) -> None:
    """Validate a single meta line and record it in ``meta``."""
    if tag not in KNOWN_META_TAGS:
        errors.append(f"Line {line_no}: unrecognized meta tag '\\{tag}'.")
        return
    if tag in meta:
        errors.append(f"Line {line_no}: duplicate meta tag '\\{tag}'.")
        return
    meta[tag] = (line_no, args)

    if tag == "title" and not _TITLE_ARG_RE.match(args):
        errors.append(f"Line {line_no}: '\\title' expects a quoted string, e.g. \\title \"My Song\".")
    if tag in ("tuning", "capo", "lyrics", "chord", "track", "staff", "voice"):
        # Optional tags whose argument shapes we do not constrain in this dialect.
        pass


def _parse_program(arg: str, line_no: int, errors: list[str]) -> int | None:
    """Parse the ``\\instrument`` argument into a General MIDI program."""
    arg = arg.strip()
    if arg.lower() == "percussion":
        errors.append(f"Line {line_no}: percussion instruments are not supported by this dialect.")
        return None
    if not arg.isdigit() or not 0 <= int(arg) <= MAX_PROGRAM:
        errors.append(
            f"Line {line_no}: invalid '\\instrument' value '{arg}', "
            f"expected a General MIDI program number between 0 and {MAX_PROGRAM}."
        )
        return None
    return int(arg)


def _note_name_to_pitch(name: str, octave: int, errors: list[str], where: str) -> int | None:
    """Convert a scientific pitch name (e.g. ``f#3``) to a MIDI number."""
    key = name.lower()
    key = _FLAT_TO_SHARP.get(key, key)
    if key not in _PITCH_VALUE:
        errors.append(f"{where}: invalid note name '{name}'.")
        return None
    pitch = (octave + 1) * 12 + _PITCH_VALUE[key]
    if not 0 <= pitch <= 127:
        errors.append(f"{where}: note '{name}{octave}' is outside the MIDI note range.")
        return None
    return pitch


def _dot_multiplier(effect: str | None, where: str, errors: list[str]) -> Fraction:
    """Return the duration multiplier implied by a ``{...}`` beat effect."""
    if not effect:
        return Fraction(1)
    idents = effect.strip("{}").split()
    if "dd" in idents:
        return DOUBLE_DOT_MULTIPLIER
    if "d" in idents:
        return DOT_MULTIPLIER
    return Fraction(1)


def _resolve_duration(raw: str | None, current: int, where: str, errors: list[str]) -> int:
    """Resolve an (optional) duration token, inheriting the previous one."""
    if raw is None:
        return current
    value = int(raw)
    if value not in VALID_DURATIONS:
        expected = ", ".join(str(d) for d in sorted(VALID_DURATIONS))
        errors.append(f"{where}: invalid duration '{raw}', expected one of {expected}.")
        return current
    return value


def _validate_body(
    body_lines: list[tuple[int, str]],
    ts_num: int,
    ts_den: int,
    program: int | None,
    errors: list[str],
) -> None:
    """Validate measures, beats, durations, and fret/string bounds."""
    body = " ".join(line for _, line in body_lines)
    first_line_no = body_lines[0][0]

    measures = body.split("|")
    if measures and not measures[-1].strip():
        measures = measures[:-1]

    current_duration = DEFAULT_DURATION
    prev_strings: frozenset[int] = frozenset()
    mode: str | None = None  # "fretted" | "pitched"
    first_beat = True
    expected = Fraction(ts_num, ts_den)

    for m_idx, measure_text in enumerate(measures, start=1):
        tokens = _tokenize_measure(measure_text)
        if not tokens:
            errors.append(f"Measure {m_idx} (line {first_line_no}): measure is empty.")
            continue

        measure_sum = Fraction(0)
        for t_idx, token in enumerate(tokens):
            where = f"Measure {m_idx}, token {t_idx + 1} ('{token}')"
            beat_sum, beat_strings, beat_mode = _parse_beat_token(
                token, where, current_duration, prev_strings, first_beat, mode, errors
            )
            if beat_mode:
                mode = beat_mode
            if beat_strings is not None:
                prev_strings = beat_strings
            first_beat = False
            measure_sum += beat_sum
            current_duration = _last_duration(token, current_duration)

        if measure_sum != expected:
            errors.append(
                f"Measure {m_idx} (line {first_line_no}): duration sum is "
                f"{measure_sum} but '\\ts {ts_num} {ts_den}' requires {expected}."
            )

    if mode == "fretted" and program is not None and program not in GUITAR_PROGRAMS:
        errors.append(
            f"\\instrument {program} is not a guitar program (24-31); "
            "fretted fret.string notes require e.g. \\instrument 25."
        )
    if not measures:
        errors.append("No measures found in the note data.")


def _last_duration(token: str, current: int) -> int:
    """Track the inherited current duration across beats (alphaTab semantics)."""
    m = _REST_RE.match(token)
    if m and m.group(1):
        return int(m.group(1))
    for regex in (_CHORD_RE, _TIE_RE, _FRETTED_RE, _PITCHED_RE):
        m = regex.match(token)
        if m:
            raw = m.groupdict().get("dur")
            if raw is not None:
                return int(raw)
            break
    return current


def _tokenize_measure(text: str) -> list[str]:
    """Split a measure into beat tokens, keeping chords in parentheses intact.

    Whitespace inside ``(...)`` belongs to the chord token, so
    ``(3.5 2.4).4`` stays a single token.
    """
    tokens: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch.isspace() and depth == 0:
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens

# __PART4__


def _parse_beat_token(
    token: str,
    where: str,
    current_duration: int,
    prev_strings: frozenset[int],
    first_beat: bool,
    mode: str | None,
    errors: list[str],
) -> tuple[Fraction, frozenset[int] | None, str | None]:
    """Parse one beat token.

    Returns ``(beat_duration_sum, beat_strings, note_kind)``. ``beat_strings``
    is ``None`` for rests/invalid tokens (the tie check then keeps the
    previous beat's strings).
    """
    # Rest: r[.duration][{effects}]  ({d}/{dd} count as dotted durations)
    m = _REST_RE.match(token)
    if m:
        dur = _resolve_duration(m.group(1), current_duration, where, errors)
        multiplier = _dot_multiplier(m.group("effect"), where, errors)
        return Fraction(1, dur) * multiplier, None, mode

    # Chord: (note note ...)[.duration][{effects}]
    m = _CHORD_RE.match(token)
    if m:
        dur = _resolve_duration(m.group("dur"), current_duration, where, errors)
        inner = m.group("notes").split()
        if not inner:
            errors.append(f"{where}: empty chord '()'.")
            return Fraction(0), None, mode
        strings: set[int] = set()
        fretted_count = 0
        chord_mode: str | None = mode
        for inner_token in inner:
            if (im := _FRETTED_INNER_RE.match(inner_token)):
                fret_s, string_s = int(im.group(1)), int(im.group(2))
                _check_fretted(fret_s, string_s, f"{where}, note '{inner_token}'", errors)
                fretted_count += 1
                if string_s in strings:
                    errors.append(
                        f"{where}, note '{inner_token}': duplicate string {string_s}; "
                        "each string can hold at most one note per beat."
                    )
                else:
                    strings.add(string_s)
                if chord_mode == "pitched":
                    errors.append(f"{where}: cannot mix fretted note '{inner_token}' with pitched notes.")
                chord_mode = chord_mode or "fretted"
            elif (im := _TIE_INNER_RE.match(inner_token)):
                if im.group(1) is None:
                    errors.append(f"{where}: tie note '{inner_token}' inside a chord needs a string, e.g. '-.1'.")
                else:
                    string_s = int(im.group(1))
                    _check_fretted(0, string_s, f"{where}, tie '{inner_token}'", errors)
                    if string_s not in prev_strings:
                        errors.append(f"{where}: tie on string {string_s} has no matching note in the previous beat.")
                    fretted_count += 1
                    if string_s in strings:
                        errors.append(
                            f"{where}, tie '{inner_token}': duplicate string {string_s}; "
                            "each string can hold at most one note per beat."
                        )
                    else:
                        strings.add(string_s)
                chord_mode = chord_mode or "fretted"
            elif (im := _PITCHED_INNER_RE.match(inner_token)):
                _note_name_to_pitch(im.group(1), int(im.group(2)), errors, f"{where}, note '{inner_token}'")
                if chord_mode == "fretted":
                    errors.append(f"{where}: cannot mix pitched note '{inner_token}' with fretted notes.")
                chord_mode = chord_mode or "pitched"
            else:
                errors.append(
                    f"{where}: invalid chord note '{inner_token}', expected 'fret.string' or a pitch name like 'c4'."
                )
        if fretted_count > MAX_STRING:
            errors.append(
                f"{where}: chord has {fretted_count} fretted notes; "
                f"a {MAX_STRING}-string staff allows at most {MAX_STRING} notes per beat."
            )
        multiplier = _dot_multiplier(m.group("effect"), where, errors)
        return Fraction(1, dur) * multiplier, frozenset(strings), chord_mode

    # Tie: -.string[.duration]  (guitar only)
    m = _TIE_RE.match(token)
    if m:
        if mode == "pitched":
            errors.append(f"{where}: ties '-' are only supported for fretted (guitar) notes.")
            return Fraction(0), None, mode
        if m.group("string") is None:
            errors.append(f"{where}: tie '-' requires a string, e.g. '-.2.4'.")
            return Fraction(0), None, mode
        string_s = int(m.group("string"))
        _check_fretted(0, string_s, where, errors)
        if first_beat:
            errors.append(f"{where}: tie '-' cannot be the first beat of the score.")
        elif string_s not in prev_strings:
            errors.append(f"{where}: tie on string {string_s} has no matching note in the previous beat.")
        dur = _resolve_duration(m.group("dur"), current_duration, where, errors)
        multiplier = _dot_multiplier(m.group("effect"), where, errors)
        return Fraction(1, dur) * multiplier, frozenset({string_s}), mode or "fretted"

    # Fretted note: fret.string[.duration][{effects}]
    fretted_m = _FRETTED_RE.match(token)
    if fretted_m and fretted_m.group("string") is not None:
        fret_s, string_s = int(fretted_m.group("fret")), int(fretted_m.group("string"))
        _check_fretted(fret_s, string_s, where, errors)
        if mode == "pitched":
            errors.append(f"{where}: cannot mix fretted note '{token}' with pitched notes.")
        dur = _resolve_duration(fretted_m.group("dur"), current_duration, where, errors)
        multiplier = _dot_multiplier(fretted_m.group("effect"), where, errors)
        return Fraction(1, dur) * multiplier, frozenset({string_s}), "fretted"

    # Pitched note: name+octave[.duration][{effects}]
    m = _PITCHED_RE.match(token)
    if m:
        _note_name_to_pitch(m.group("name"), int(m.group("octave")), errors, where)
        if mode == "fretted":
            errors.append(f"{where}: cannot mix pitched note '{token}' with fretted notes.")
        dur = _resolve_duration(m.group("dur"), current_duration, where, errors)
        multiplier = _dot_multiplier(m.group("effect"), where, errors)
        return Fraction(1, dur) * multiplier, None, "pitched"

    if fretted_m:
        errors.append(f"{where}: fretted note '{token}' is missing a string (alphaTab requires fret.string.duration).")
    else:
        errors.append(f"{where}: unrecognized token '{token}'.")
    return Fraction(0), None, mode


def _check_fretted(fret: int, string: int, where: str, errors: list[str]) -> None:
    """Validate fret/string bounds for a 6-string guitar staff."""
    if not MIN_FRET <= fret <= MAX_FRET:
        errors.append(f"{where}: fret {fret} out of range {MIN_FRET}-{MAX_FRET}.")
    if not MIN_STRING <= string <= MAX_STRING:
        errors.append(f"{where}: string {string} out of range {MIN_STRING}-{MAX_STRING} (6-string tuning).")
