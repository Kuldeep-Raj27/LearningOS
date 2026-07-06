"""
engine/session_store.py
State storage module for tracking persistent student learning sessions.
"""
from engine.belief import BeliefState

# Central in-memory registry mapping session_id -> BeliefState
SESSIONS: dict[str, BeliefState] = {}

def get_state(session_id: str) -> BeliefState | None:
    """Retrieve the accumulated BeliefState for a session, or None if new."""
    return SESSIONS.get(session_id)

def save_state(session_id: str, state: BeliefState) -> None:
    """Persist or overwrite the session's BeliefState."""
    SESSIONS[session_id] = state

def clear_state(session_id: str) -> None:
    """Evict a session from memory entirely."""
    if session_id in SESSIONS:
        del SESSIONS[session_id]

def has_state(session_id: str) -> bool:
    """Check if a session already has initialized historical state."""
    return session_id in SESSIONS
