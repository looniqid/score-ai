"""Pydantic schemas for Step 1 backend endpoints."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str


class MockScoreResponse(BaseModel):
    """Response model for GET /api/mock-score."""

    title: str
    bpm: int
    time_signature: str
    instrument: str
    alphatex: str


class TranscribeResponse(BaseModel):
    """Response model for POST /api/transcribe (REQUIREMENTS.md section 4)."""

    job_id: str
    bpm: int
    time_signature: str
    instrument: str
    alphatex: str
    warnings: list[str]


class TranscribeErrorDetail(BaseModel):
    """Structured error payload returned inside FastAPI's ``detail`` field."""

    code: str
    message: str
