"""FastAPI entry point for Score-AI (Step 1 + Step 3.1: transcription)."""

import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from app.config import (
    get_cors_origins,
    get_max_audio_duration_s,
    get_max_upload_bytes,
    get_temp_dir,
)
from app.schemas import (
    HealthResponse,
    MockScoreResponse,
    TranscribeErrorDetail,
    TranscribeResponse,
)
from app.services.audio_fetcher import (
    AudioFetchError,
    AudioTooLongError,
    FFmpegUnavailableError,
    UnsupportedAudioFormatError,
    download_audio,
    enforce_duration_limit,
    normalize_to_wav,
    save_upload,
)
from app.services.midi_to_alphatex import ConversionResult
from app.services.transcriber import TranscriptionError, transcribe_wav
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


def _run_transcription_pipeline(
    *,
    upload_bytes: bytes,
    upload_filename: str,
    url: Optional[str],
    bpm: Optional[int],
    time_signature: str,
    instrument: str,
    quantize: str,
) -> ConversionResult:
    """Synchronous pipeline: fetch -> normalize -> transcribe inside a temp workspace.

    The ``temp_workspace`` context manager removes every intermediate file
    (upload, yt-dlp download, WAV, MIDI) on both success and failure.
    """
    with temp_workspace(base_dir=get_temp_dir()) as workspace:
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
        title = Path(upload_filename).stem or "Untitled"
        return transcribe_wav(
            wav_path,
            bpm=bpm,
            time_signature=time_signature,
            instrument=instrument,
            quantize=quantize,
            title=title,
        )


@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    bpm: Optional[int] = Form(None),
    time_signature: str = Form("4/4"),
    instrument: str = Form("guitar"),
    quantize: str = Form("16th"),
) -> TranscribeResponse:
    """Transcribe an uploaded audio file or a URL into validated alphaTex."""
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

    upload_bytes = b""
    upload_filename = ""
    if has_file:
        upload_filename = file.filename or ""
        max_bytes = get_max_upload_bytes()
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
                    detail=_error(
                        "upload_too_large",
                        f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit.",
                    ),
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
    )

    return TranscribeResponse(
        job_id=str(uuid.uuid4()),
        bpm=result.bpm,
        time_signature=time_signature,
        instrument=instrument,
        alphatex=result.alphatex,
        warnings=result.warnings,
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
