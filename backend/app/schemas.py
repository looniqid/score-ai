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
