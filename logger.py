"""
logger.py
Phase 10: Research Logging

Appends a structured JSONL entry to docs/research_log.jsonl for every
pipeline run — whether triggered by the replay simulator or the HTTP API.

Log format: one JSON object per line (JSONL), UTF-8, append-only.

Each entry contains:
  timestamp        : ISO-8601 UTC string
  source           : "api" | "replay"
  input            : problem operands + student answer
  signals          : list of detected signal ids
  evidence_vector  : { signal_id: weight }
  belief_vector    : { misconception_id: normalised_score }
  top_misconception: id string or null
  policy           : policy id string
  explanation      : list of plain-English evidence descriptions

Design constraints
------------------
- append_entry() is the only function with side-effects (file I/O).
- build_entry() is a pure function — testable without touching the disk.
- Log directory is created automatically if absent.
- Errors writing the log raise immediately (fail loudly).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path("docs") / "research_log.jsonl"


# ── Pure: build a log entry dict ─────────────────────────────────────────────

def build_entry(
    *,
    source: str,                       # "api" or "replay"
    session_id: str,
    a_num: int, a_den: int,
    b_num: int, b_den: int,
    ans_num: int, ans_den: int,
    signals: list[str],
    evidence_vector: dict[str, float],
    belief_vector: dict[str, float],
    top_misconception: str | None,
    policy: str,
    explanation: list[str],
) -> dict:
    """
    Build a log entry dict without any I/O.

    Parameters match the fields described in the module docstring.
    The timestamp is set to the current UTC time at the moment of the call.

    Returns
    -------
    A plain dict ready to be serialised and appended to the log.
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "session_id": session_id,
        "input": {
            "a": f"{a_num}/{a_den}",
            "b": f"{b_num}/{b_den}",
            "answer": f"{ans_num}/{ans_den}",
        },
        "signals": signals,
        "evidence_vector": evidence_vector,
        "belief_vector": belief_vector,
        "top_misconception": top_misconception,
        "policy": policy,
        "explanation": explanation,
    }


# ── Impure: append one entry to the log file ─────────────────────────────────

def append_entry(entry: dict, log_path: Path = LOG_PATH) -> None:
    """
    Serialise and append one log entry as a JSONL line.

    Creates the log directory and file if they do not exist.
    Raises OSError / IOError on write failure — never silently ignores errors.

    Parameters
    ----------
    entry    : dict produced by build_entry()
    log_path : target file path (defaults to LOG_PATH)
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Convenience wrapper: log one runtime DiagnosisResult ────────────────────

def log_diagnosis(
    *,
    source: str,
    a_num: int, a_den: int,
    b_num: int, b_den: int,
    ans_num: int, ans_den: int,
    result,                    # engine.runtime.DiagnosisResult
    log_path: Path = LOG_PATH,
) -> None:
    """
    Build and immediately append a log entry from a DiagnosisResult.

    Parameters
    ----------
    source   : "api" or "replay"
    a_*, b_* : integer numerator/denominator of the two operand fractions
    ans_*    : integer numerator/denominator of the student answer
    result   : DiagnosisResult from engine.runtime.run()
    log_path : override for testing
    """
    entry = build_entry(
        source=source,
        session_id=getattr(result, "session_id", "unknown_api_session"),
        a_num=a_num, a_den=a_den,
        b_num=b_num, b_den=b_den,
        ans_num=ans_num, ans_den=ans_den,
        signals=result.signals,
        evidence_vector=result.belief_vector,   # vector after normalisation
        belief_vector=result.belief_vector,
        top_misconception=result.top_misconception,
        policy=result.policy,
        explanation=result.explanation,
    )
    append_entry(entry, log_path)
