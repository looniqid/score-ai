"""FastAPI entry point for Score-AI (Step 1 + Step 3.1: transcription)."""

import io
import re
import uuid
from pathlib import Path
from typing import Optional, Sequence

import pretty_midi
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from app.config import (
    GUITAR_FRET_MAX,
    GUITAR_FRET_MIN,
    get_arrangement_mode,
    get_cors_origins,
    get_default_transcription_backend,
    get_default_transcription_preset,
    get_drop_high_out_of_range_notes,
    get_max_audio_duration_s,
    get_max_guitar_fret_audio,
    get_max_midi_upload_bytes,
    get_max_upload_bytes,
    get_overtone_filter_enabled,
    get_temp_dir,
    get_use_audio_beat_tracking,
)
from app.schemas import (
    HealthResponse,
    MockScoreResponse,
    NotesToAlphatexRequest,
    NotesToAlphatexResponse,
    NotesToMidiRequest,
    TranscribeBackendInfo,
    TranscribeErrorDetail,
    TranscribeNote,
    TranscribeOptionsResponse,
    TranscribePresetInfo,
    TranscribeResponse,
    TranscriptionAdvancedOptions,
)
from app.services.audio_fetcher import (
    AudioFetchError,
    AudioTooLongError,
    FFmpegUnavailableError,
    InvalidMidiError,
    UnsupportedAudioFormatError,
    download_audio,
    enforce_duration_limit,
    is_midi_filename,
    normalize_to_wav,
    save_upload,
)
from app.services.midi_to_alphatex import (
    ConversionResult,
    DEFAULT_BPM,
    GUITAR_PROGRAM,
    MAX_BPM,
    MIN_BPM,
    PIANO_PROGRAM,
)
from app.services.transcriber import (
    TranscriptionError,
    convert_midi_to_validated_alphatex,
    transcribe_wav,
)
from app.services.transcription_backends import (
    get_backend,
    get_preset,
    list_backends,
    list_presets,
)
from app.utils.temp_files import temp_workspace

app = FastAPI(
    title="Score-AI Backend",
    version="0.1.0",
    description="Lightweight audio transcription & AI arrangement backend.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MOCK_ALPHATEX = """\\title "C Major Practice Etude"
\\tempo 90
\\ts 4 4
\\instrument 25
.
3.5.4 2.4.4 0.3.4 1.2.4 |
0.1.4 1.2.4 0.3.4 (3.5 2.4 0.3 1.2 0.1).4"""


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.get("/api/mock-score", response_model=MockScoreResponse)
def get_mock_score() -> MockScoreResponse:
    """Return a hardcoded 2-measure guitar alphaTex sample for rendering verification."""
    return MockScoreResponse(
        title="C Major Practice Etude",
        bpm=90,
        time_signature="4/4",
        instrument="guitar",
        alphatex=MOCK_ALPHATEX,
    )


# --- Step 3.1: POST /api/transcribe ----------------------------------------

_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _error(code: str, message: str) -> dict:
    """Build a structured error payload for FastAPI's ``detail`` field."""
    return TranscribeErrorDetail(code=code, message=message).model_dump()


# --- v2 Step 1: advanced transcription option form parsing -------------------


_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _clean_optional_form(raw: Optional[str]) -> Optional[str]:
    """Treat omitted, empty, and whitespace-only form fields as unset."""
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _parse_optional_bool(
    raw: Optional[str], *, field: str, code: str
) -> Optional[bool]:
    """Parse an optional boolean form field; empty/omitted -> ``None`` (server default)."""
    cleaned = _clean_optional_form(raw)
    if cleaned is None:
        return None
    lowered = cleaned.lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise HTTPException(
        status_code=422,
        detail=_error(
            code,
            f"{field} must be a boolean (true/false/1/0/yes/no/on/off).",
        ),
    )


def _parse_optional_fret(raw: Optional[str]) -> Optional[int]:
    """Parse the optional max-guitar-fret form field as an int 0-22."""
    cleaned = _clean_optional_form(raw)
    if cleaned is None:
        return None
    try:
        value = int(cleaned)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_max_guitar_fret_audio",
                f"max_guitar_fret_audio must be an integer between "
                f"{GUITAR_FRET_MIN} and {GUITAR_FRET_MAX}.",
            ),
        )
    if not GUITAR_FRET_MIN <= value <= GUITAR_FRET_MAX:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_max_guitar_fret_audio",
                f"max_guitar_fret_audio must be an integer between "
                f"{GUITAR_FRET_MIN} and {GUITAR_FRET_MAX}.",
            ),
        )
    return value


def _parse_optional_arrangement(raw: Optional[str]) -> Optional[str]:
    """Parse the optional arrangement-mode form field ("faithful"/"playable")."""
    cleaned = _clean_optional_form(raw)
    if cleaned is None:
        return None
    lowered = cleaned.lower()
    if lowered not in ("faithful", "playable"):
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_arrangement_mode",
                "arrangement_mode must be 'faithful' or 'playable'.",
            ),
        )
    return lowered


def _validate_transcription_backend(raw: Optional[str]) -> str:
    """Resolve + validate the transcription backend (unknown/unavailable -> 422).

    Resolves the request override against the ``TRANSCRIPTION_BACKEND``
    server default, so a misconfigured environment also fails loudly with
    a clear message instead of silently falling back.
    """
    cleaned = _clean_optional_form(raw)
    resolved = cleaned if cleaned is not None else get_default_transcription_backend()
    try:
        backend = get_backend(resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_transcription_backend", str(exc)),
        )
    available, reason = backend.availability()
    if not available:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "transcription_backend_unavailable",
                f"transcription backend '{resolved}' is unavailable: {reason}",
            ),
        )
    return resolved


def _validate_transcription_preset(raw: Optional[str]) -> str:
    """Resolve + validate the sensitivity preset against the registry (unknown -> 422)."""
    cleaned = _clean_optional_form(raw)
    resolved = cleaned if cleaned is not None else get_default_transcription_preset()
    try:
        get_preset(resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_transcription_preset", str(exc)),
        )
    return resolved


@app.get("/api/transcribe-options", response_model=TranscribeOptionsResponse)
def get_transcribe_options() -> TranscribeOptionsResponse:
    """Return the live server defaults for the advanced transcription options."""
    backend_infos: list[TranscribeBackendInfo] = []
    for backend in list_backends():
        available, reason = backend.availability()
        backend_infos.append(
            TranscribeBackendInfo(
                id=backend.id,
                label=backend.label,
                description=backend.description,
                available=available,
                unavailable_reason=reason,
            )
        )
    return TranscribeOptionsResponse(
        use_audio_beat_tracking=get_use_audio_beat_tracking(),
        overtone_filter_enabled=get_overtone_filter_enabled(),
        drop_high_out_of_range_notes=get_drop_high_out_of_range_notes(),
        max_guitar_fret_audio=get_max_guitar_fret_audio(),
        guitar_fret_min=GUITAR_FRET_MIN,
        guitar_fret_max=GUITAR_FRET_MAX,
        arrangement_mode=get_arrangement_mode(),
        transcription_backend=get_default_transcription_backend(),
        transcription_preset=get_default_transcription_preset(),
        transcription_backends=backend_infos,
        transcription_presets=[
            TranscribePresetInfo(id=p.id, label=p.label, description=p.description)
            for p in list_presets()
        ],
    )


def _load_midi_upload(midi_path: Path) -> pretty_midi.PrettyMIDI:
    """Parse an uploaded ``.mid``/``.midi`` file, rejecting corrupted input."""
    try:
        return pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as exc:
        raise InvalidMidiError(
            f"The uploaded MIDI file could not be parsed (corrupted or not a "
            f"standard MIDI file): {exc}"
        ) from exc


def _run_transcription_pipeline(
    *,
    upload_bytes: bytes,
    upload_filename: str,
    url: Optional[str],
    bpm: Optional[int],
    time_signature: str,
    instrument: str,
    quantize: str,
    mode: str,
    advanced: TranscriptionAdvancedOptions,
) -> ConversionResult:
    """Synchronous pipeline: fetch -> normalize -> transcribe inside a temp workspace.

    Uploaded ``.mid``/``.midi`` files take the fast path: ffmpeg and
    basic-pitch are skipped entirely and the parsed ``PrettyMIDI`` goes
    straight into the shared converter + validator stage. The
    ``temp_workspace`` context manager removes every intermediate file
    (upload, yt-dlp download, WAV, MIDI) on both success and failure.

    ``advanced`` carries the optional per-request overrides. Except for
    ``arrangement_mode`` (also honored on the ``.mid``/``.midi`` fast path
    as an opt-in) they only apply to the audio transcription path; the
    fast path ignores them and appends a warning whenever any were
    supplied.
    """
    with temp_workspace(base_dir=get_temp_dir()) as workspace:
        title = Path(upload_filename).stem or "Untitled"
        if upload_bytes and is_midi_filename(upload_filename):
            # Direct MIDI upload: no ffmpeg, no ONNX transcription, and no
            # overtone suppression (intentional soft octave voicings in a
            # clean MIDI file are real notes, not transcription artifacts).
            midi_path = save_upload(upload_bytes, upload_filename, workspace)
            midi = _load_midi_upload(midi_path)
            # A tiny malformed MIDI file can encode a multi-hour timeline
            # that would hang the converter; enforce the same duration cap
            # as the audio path.
            end_time = midi.get_end_time()
            max_duration_s = get_max_audio_duration_s()
            if end_time > max_duration_s:
                raise AudioTooLongError(
                    f"The MIDI file spans {end_time:.0f}s, exceeding the "
                    f"{max_duration_s:.0f}s limit."
                )
            result = convert_midi_to_validated_alphatex(
                midi,
                bpm=bpm,
                time_signature=time_signature,
                instrument=instrument,
                quantize=quantize,
                title=title,
                mode=mode,
                overtone_filter_enabled=False,
                # Intentionally high notes in a clean MIDI file are real:
                # keep octave folding instead of dropping them like the
                # audio path drops overtone artifacts.
                drop_high_out_of_range=False,
                # v3.2: clean-MIDI uploads default to the faithful
                # (historical) arrangement, but an explicit
                # arrangement_mode override IS honored (opt-in) -- unlike
                # the other advanced options, which are audio-path-only.
                arrangement=(
                    "faithful"
                    if advanced.arrangement_mode is None
                    else advanced.arrangement_mode
                ),
            )
            supplied_overrides = [
                field_name
                for field_name, value in (
                    ("use_audio_beat_tracking", advanced.use_audio_beat_tracking),
                    ("overtone_filter_enabled", advanced.overtone_filter_enabled),
                    (
                        "drop_high_out_of_range_notes",
                        advanced.drop_high_out_of_range_notes,
                    ),
                    ("max_guitar_fret_audio", advanced.max_guitar_fret_audio),
                    ("transcription_backend", advanced.transcription_backend),
                    ("transcription_preset", advanced.transcription_preset),
                )
                if value is not None
            ]
            if supplied_overrides:
                result.warnings.append(
                    "Advanced transcription options ("
                    + ", ".join(supplied_overrides)
                    + ") apply to the audio path only and were ignored for "
                    "this direct .mid/.midi upload."
                )
            return result

        max_duration_s = get_max_audio_duration_s()
        if upload_bytes:
            input_path = save_upload(upload_bytes, upload_filename, workspace)
        else:
            input_path = download_audio(url, workspace, max_duration_s=max_duration_s)
        # Truncate the output during conversion so multi-hour inputs cannot
        # produce huge WAVs before the duration check rejects them.
        wav_path = normalize_to_wav(
            input_path, workspace, max_duration_s=max_duration_s
        )
        enforce_duration_limit(wav_path, max_duration_s)
        return transcribe_wav(
            wav_path,
            bpm=bpm,
            time_signature=time_signature,
            instrument=instrument,
            quantize=quantize,
            title=title,
            mode=mode,
            use_audio_beat_tracking=advanced.use_audio_beat_tracking,
            overtone_filter_enabled=advanced.overtone_filter_enabled,
            drop_high_out_of_range_notes=advanced.drop_high_out_of_range_notes,
            max_guitar_fret_audio=advanced.max_guitar_fret_audio,
            transcription_backend=advanced.transcription_backend,
            transcription_preset=advanced.transcription_preset,
            arrangement_mode=advanced.arrangement_mode,
        )


@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    bpm: Optional[int] = Form(None),
    time_signature: str = Form("4/4"),
    instrument: str = Form("guitar"),
    quantize: str = Form("16th"),
    mode: str = Form("full"),
    use_audio_beat_tracking: Optional[str] = Form(None),
    overtone_filter_enabled: Optional[str] = Form(None),
    drop_high_out_of_range_notes: Optional[str] = Form(None),
    max_guitar_fret_audio: Optional[str] = Form(None),
    transcription_backend: Optional[str] = Form(None),
    transcription_preset: Optional[str] = Form(None),
    arrangement_mode: Optional[str] = Form(None),
) -> TranscribeResponse:
    """Transcribe an uploaded audio/MIDI file or a URL into validated alphaTex."""
    has_file = file is not None
    has_url = bool(url and url.strip())
    if has_file == has_url:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "mutually_exclusive_source",
                "Provide exactly one of 'file' (multipart upload) or 'url'.",
            ),
        )

    if instrument not in ("guitar", "piano"):
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_instrument", "instrument must be 'guitar' or 'piano'."
            ),
        )
    if quantize not in ("8th", "16th"):
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_quantize", "quantize must be '8th' or '16th'."),
        )
    if mode not in ("full", "lead"):
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_mode", "mode must be 'full' or 'lead'."),
        )

    # Advanced options: omitted / empty / whitespace-only fields mean "use
    # the server default" (None); malformed non-empty values get structured
    # 422 errors. The .mid/.midi fast path later ignores valid overrides.
    advanced = TranscriptionAdvancedOptions(
        use_audio_beat_tracking=_parse_optional_bool(
            use_audio_beat_tracking,
            field="use_audio_beat_tracking",
            code="invalid_use_audio_beat_tracking",
        ),
        overtone_filter_enabled=_parse_optional_bool(
            overtone_filter_enabled,
            field="overtone_filter_enabled",
            code="invalid_overtone_filter_enabled",
        ),
        drop_high_out_of_range_notes=_parse_optional_bool(
            drop_high_out_of_range_notes,
            field="drop_high_out_of_range_notes",
            code="invalid_drop_high_out_of_range_notes",
        ),
        max_guitar_fret_audio=_parse_optional_fret(max_guitar_fret_audio),
        transcription_backend=_clean_optional_form(transcription_backend),
        transcription_preset=_clean_optional_form(transcription_preset),
        arrangement_mode=_parse_optional_arrangement(arrangement_mode),
    )
    # Resolve + validate the backend and preset against the registry (the
    # resolved server default is validated too, so a misconfigured env
    # fails loudly). The raw (None-able) values stay in `advanced` so the
    # MIDI fast path can report them as ignored overrides; transcribe_wav
    # resolves them again against the same defaults.
    _validate_transcription_backend(transcription_backend)
    _validate_transcription_preset(transcription_preset)

    upload_bytes = b""
    upload_filename = ""
    if has_file:
        upload_filename = file.filename or ""
        midi_upload = is_midi_filename(upload_filename)
        # Choose the streaming read limit BEFORE buffering any bytes: MIDI
        # uploads get the much smaller dedicated cap instead of buffering up
        # to the full audio limit first.
        max_bytes = (
            get_max_midi_upload_bytes() if midi_upload else get_max_upload_bytes()
        )
        limit_code = "midi_too_large" if midi_upload else "upload_too_large"
        limit_message = (
            f"MIDI upload exceeds the {max_bytes // (1024 * 1024)} MB limit."
            if midi_upload
            else f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit."
        )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await file.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=_error(limit_code, limit_message),
                )
            chunks.append(chunk)
        upload_bytes = b"".join(chunks)
        await file.close()

    result = await run_in_threadpool(
        _run_transcription_pipeline,
        upload_bytes=upload_bytes,
        upload_filename=upload_filename,
        url=url if has_url else None,
        bpm=bpm,
        time_signature=time_signature,
        instrument=instrument,
        quantize=quantize,
        mode=mode,
        advanced=advanced,
    )

    return TranscribeResponse(
        job_id=str(uuid.uuid4()),
        bpm=result.bpm,
        time_signature=time_signature,
        instrument=instrument,
        alphatex=result.alphatex,
        warnings=result.warnings,
        # v3.1 piano roll: the post-filter / pre-quantization note list
        # (cutpoint captured inside the converter) plus its total duration.
        notes=[
            TranscribeNote(
                id=f"n{i}",
                pitch=note.pitch,
                start_s=note.start_s,
                end_s=note.end_s,
                velocity=note.velocity,
            )
            for i, note in enumerate(result.notes)
        ],
        duration_s=result.duration_s,
    )


# --- v3.1 Step 1: piano-roll note re-entry endpoints ------------------------


_MAX_NOTES_PER_REQUEST = 5000
_MIDI_FILENAME_UNSAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _notes_to_pretty_midi(
    notes: Sequence[TranscribeNote],
    *,
    instrument: str,
    tempo_bpm: Optional[int],
) -> pretty_midi.PrettyMIDI:
    """Build an in-memory single-instrument PrettyMIDI from edited notes.

    No temp files, no ffmpeg, no basic-pitch: the edited notes are already
    the source of truth, so this only reconstructs the MIDI container the
    converter stage expects (guitar program 25 / piano program 1, exact
    per-note velocities preserved).
    """
    initial_tempo = (
        tempo_bpm
        if tempo_bpm is not None and MIN_BPM <= tempo_bpm <= MAX_BPM
        else DEFAULT_BPM
    )
    pm = pretty_midi.PrettyMIDI(resolution=480, initial_tempo=initial_tempo)
    program = GUITAR_PROGRAM if instrument == "guitar" else PIANO_PROGRAM
    inst = pretty_midi.Instrument(program=program)
    for note in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(note.velocity),
                pitch=int(note.pitch),
                start=float(note.start_s),
                end=float(note.end_s),
            )
        )
    pm.instruments.append(inst)
    return pm


def _validate_notes_request(
    notes: Sequence[TranscribeNote], tempo_bpm: Optional[int]
) -> None:
    """Shared request-level guards for the v3.1 note re-entry endpoints."""
    if tempo_bpm is not None and not MIN_BPM <= tempo_bpm <= MAX_BPM:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_bpm",
                f"tempo_bpm must be between {MIN_BPM} and {MAX_BPM}.",
            ),
        )
    if not notes:
        # Reject BEFORE max(end_s) / min(start_s) would raise on an empty
        # sequence; both note re-entry endpoints share this guard.
        raise HTTPException(
            status_code=422,
            detail=_error(
                "empty_notes", "notes must contain at least one note."
            ),
        )
    if len(notes) > _MAX_NOTES_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "too_many_notes",
                f"notes exceeds the {_MAX_NOTES_PER_REQUEST}-note limit.",
            ),
        )
    span_s = max(n.end_s for n in notes) - min(n.start_s for n in notes)
    max_duration_s = get_max_audio_duration_s()
    if span_s > max_duration_s:
        raise HTTPException(
            status_code=422,
            detail=_error(
                "notes_span_too_long",
                f"The notes span {span_s:.0f}s, exceeding the "
                f"{max_duration_s:.0f}s limit.",
            ),
        )


@app.post("/api/notes-to-alphatex", response_model=NotesToAlphatexResponse)
async def notes_to_alphatex(
    request: NotesToAlphatexRequest,
) -> NotesToAlphatexResponse:
    """Convert edited piano-roll notes into validated alphaTex.

    Re-runs the converter stage (tempo resolution, quantization, guitar
    clamping, fret-aware alignment, segmentation, validation) directly on an
    in-memory ``PrettyMIDI`` built from the edited notes -- basic-pitch and
    ffmpeg are never involved. With the default ``skip_cleanup=True`` the
    note list is the source of truth (no ghost / velocity / merge /
    overtone / lead re-filtering), so a hand-added quiet or very short note
    survives verbatim; pass ``skip_cleanup=False`` to opt back into the
    standard denoising.
    """
    if request.instrument not in ("guitar", "piano"):
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_instrument", "instrument must be 'guitar' or 'piano'."
            ),
        )
    if request.quantize not in ("8th", "16th"):
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_quantize", "quantize must be '8th' or '16th'."),
        )
    if request.mode not in ("full", "lead"):
        raise HTTPException(
            status_code=422,
            detail=_error("invalid_mode", "mode must be 'full' or 'lead'."),
        )
    if request.arrangement not in ("faithful", "playable"):
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_arrangement",
                "arrangement must be 'faithful' or 'playable'.",
            ),
        )
    _validate_notes_request(request.notes, request.tempo_bpm)

    def _convert() -> ConversionResult:
        midi = _notes_to_pretty_midi(
            request.notes,
            instrument=request.instrument,
            tempo_bpm=request.tempo_bpm,
        )
        return convert_midi_to_validated_alphatex(
            midi,
            bpm=request.tempo_bpm,
            time_signature=request.time_signature,
            instrument=request.instrument,
            quantize=request.quantize,
            title=request.title,
            mode=request.mode,
            # Pinned exactly like the direct .mid upload fast path, so env
            # toggles can never re-filter the edited notes.
            overtone_filter_enabled=False,
            drop_high_out_of_range=False,
            skip_cleanup=request.skip_cleanup,
            arrangement=request.arrangement,
        )

    result = await run_in_threadpool(_convert)
    return NotesToAlphatexResponse(
        alphatex=result.alphatex,
        bpm=result.bpm,
        time_signature=request.time_signature,
        instrument=request.instrument,
        warnings=result.warnings,
    )


@app.post("/api/notes-to-midi")
async def notes_to_midi(request: NotesToMidiRequest) -> Response:
    """Export the edited piano-roll notes as a velocity-preserving ``.mid``.

    Clearly separated from alphaTab's client-side default-velocity ``.mid``
    export: the Standard MIDI File is rebuilt server-side with the exact
    per-note velocities of the edited note list (alphaTex encodes none).
    """
    if request.instrument not in ("guitar", "piano"):
        raise HTTPException(
            status_code=422,
            detail=_error(
                "invalid_instrument", "instrument must be 'guitar' or 'piano'."
            ),
        )
    _validate_notes_request(request.notes, request.tempo_bpm)

    def _render() -> bytes:
        midi = _notes_to_pretty_midi(
            request.notes,
            instrument=request.instrument,
            tempo_bpm=request.tempo_bpm,
        )
        buffer = io.BytesIO()
        midi.write(buffer)
        return buffer.getvalue()

    data = await run_in_threadpool(_render)
    # ASCII-safe download stem: strip filesystem-unsafe characters, keep only
    # printable ASCII (non-ASCII titles fall back to a generic name so the
    # Content-Disposition header never carries raw bytes).
    stem = _MIDI_FILENAME_UNSAFE_RE.sub("_", request.title or "")
    stem = "".join(ch for ch in stem if ch.isascii() and ch.isprintable())
    stem = stem.strip("._ ")
    filename = stem or "score"
    return Response(
        content=data,
        media_type="audio/midi",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}.mid"',
        },
    )


# --- Step 3.1: service-layer exception -> HTTP error mapping ---------------


@app.exception_handler(UnsupportedAudioFormatError)
async def _handle_unsupported_audio_format(
    request: Request, exc: UnsupportedAudioFormatError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": _error("unsupported_audio_format", str(exc))},
    )


@app.exception_handler(InvalidMidiError)
async def _handle_invalid_midi(request: Request, exc: InvalidMidiError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": _error("invalid_midi_file", str(exc))},
    )


@app.exception_handler(AudioTooLongError)
async def _handle_audio_too_long(
    request: Request, exc: AudioTooLongError
) -> JSONResponse:
    return JSONResponse(
        status_code=413,
        content={"detail": _error("audio_too_long", str(exc))},
    )


@app.exception_handler(FFmpegUnavailableError)
async def _handle_ffmpeg_unavailable(
    request: Request, exc: FFmpegUnavailableError
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": _error("ffmpeg_unavailable", str(exc))},
    )


@app.exception_handler(AudioFetchError)
async def _handle_audio_fetch_error(
    request: Request, exc: AudioFetchError
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"detail": _error("audio_fetch_failed", str(exc))},
    )


@app.exception_handler(ValueError)
async def _handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": _error("invalid_parameter", str(exc))},
    )


@app.exception_handler(TranscriptionError)
async def _handle_transcription_error(
    request: Request, exc: TranscriptionError
) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": _error("transcription_failed", str(exc))},
    )
