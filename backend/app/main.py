"""FastAPI entry point for Score-AI (Step 1: Health & Mock alphaTex)."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_cors_origins
from app.schemas import HealthResponse, MockScoreResponse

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
