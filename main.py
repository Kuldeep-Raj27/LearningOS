"""
Learning OS — main.py
Phase 6: Runtime Pipeline wired into a POST /diagnose endpoint.

Start the server:
    uvicorn main:app --reload --port 8000

Then open: http://localhost:8000
"""

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from engine.evidence import Fraction
from engine.runtime import StudentEvent, run as pipeline_run
from logger import log_diagnosis
import engine.session_store as session_store

# ---------------------------------------------------------------------------
# Load curriculum once at startup (not per-request)
# ---------------------------------------------------------------------------

with open("curriculum/fractions.yaml", encoding="utf-8") as _f:
    CURRICULUM: dict = yaml.safe_load(_f)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Learning OS",
    description="Minimal research prototype for fraction-addition misconception detection.",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class DiagnoseRequest(BaseModel):
    """
    One student response to a fraction-addition problem.

    Fields
    ------
    a_numerator, a_denominator   : first operand  (e.g. 3 and 4 for 3/4)
    b_numerator, b_denominator   : second operand (e.g. 2 and 5 for 2/5)
    student_numerator,
    student_denominator          : student's answer (e.g. 5 and 9 for 5/9)
    """
    session_id: str  # Track individual learner session history
    a_numerator: int
    a_denominator: int
    b_numerator: int
    b_denominator: int
    student_numerator: int
    student_denominator: int

    @field_validator("session_id")
    @classmethod
    def session_id_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("session_id cannot be empty or whitespace.")
        return v

    @field_validator("a_denominator", "b_denominator", "student_denominator")
    @classmethod
    def denominator_nonzero(cls, v: int) -> int:
        if v == 0:
            raise ValueError("Denominator cannot be zero.")
        return v


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    """Serve the frontend homepage."""
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
def health() -> dict:
    """Health-check endpoint — confirms the server is running."""
    return {"status": "ok", "phase": 6}


@app.post("/diagnose")
def diagnose(req: DiagnoseRequest) -> dict:
    """
    Run the full diagnostic pipeline for one student response.

    Returns belief vector, top misconception, chosen policy, and explanation.
    """
    event = StudentEvent(
        a=Fraction(req.a_numerator, req.a_denominator),
        b=Fraction(req.b_numerator, req.b_denominator),
        answer=Fraction(req.student_numerator, req.student_denominator),
    )

    try:
        # Pass session_id explicitly down to the engine runner
        result = pipeline_run(event, CURRICULUM, session_id=req.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    log_diagnosis(
        source="api",
        a_num=req.a_numerator,   a_den=req.a_denominator,
        b_num=req.b_numerator,   b_den=req.b_denominator,
        ans_num=req.student_numerator, ans_den=req.student_denominator,
        result=result,
    )

    return {
        "belief_vector": result.belief_vector,
        "top_misconception": result.top_misconception,
        "policy": result.policy,
        "policy_message": result.policy_message,
        "explanation": result.explanation,
        "signals": result.signals,
    }

@app.get("/debug/session/{session_id}")
def debug_session(session_id: str):
    """Inspect tracking variables for a targeted session."""
    state = session_store.get_state(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="No active session found with that identifier.")
    return {
        "session_id": session_id,
        "observation_count": state.observation_count,
        "raw_scores": state.scores
    }
