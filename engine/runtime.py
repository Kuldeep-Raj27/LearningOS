"""
engine/runtime.py
Phase 6: Runtime Pipeline

Wires the three engines in sequence:
    Student Event → Evidence → Belief → Policy → Result

Design constraints
------------------
- Pure function: no globals, no hidden state, no I/O.
- Deterministic: same inputs always produce the same output.
- Each call is one self-contained observation (belief is initialised fresh
  per call; multi-event sessions are handled by the Replay Simulator in
  Phase 8 which folds events one at a time).
"""

from dataclasses import dataclass

import engine.evidence as evidence_engine
import engine.belief as belief_engine
import engine.policy as policy_engine
from engine.evidence import Fraction, EvidenceResult
from engine.belief import BeliefState
from engine.policy import PolicyResult
import engine.session_store as session_store


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StudentEvent:
    """One student response to a fraction-addition problem."""
    a: Fraction           # first operand  (e.g. 3/4)
    b: Fraction           # second operand (e.g. 2/5)
    answer: Fraction      # student's submitted answer (e.g. 5/9)


@dataclass(frozen=True)
class DiagnosisResult:
    """Full output of one pipeline run."""
    belief_vector: dict[str, float]   # normalized belief per misconception
    top_misconception: str | None     # dominant misconception id, or None
    policy: str                       # policy id (e.g. "CONCEPT_REMINDER")
    policy_message: str               # instructional text from curriculum
    explanation: list[str]            # plain-English evidence explanations
    signals: list[str]                # raw signal ids that fired


# ---------------------------------------------------------------------------
# Curriculum helpers
# ---------------------------------------------------------------------------

def _max_weight(evidence_weights: dict[str, float]) -> float:
    """Sum of all evidence weights — the ceiling for one perfect observation."""
    return sum(evidence_weights.values())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(event: StudentEvent, curriculum: dict, session_id: str) -> DiagnosisResult:
    """Execute the full diagnostic pipeline tracking state persistently over time."""
    misconception   = curriculum["misconception"]
    mid             = misconception["id"]
    weights         = misconception["evidence_weights"]
    policies        = [curriculum["policy"]]
    threshold       = curriculum["exit_condition"]["min_belief_threshold"]

    # ── Stage 0: Session State Management ────────────────────────────────────
    # Check if the store contains an existing historical state for this learner
    if session_store.has_state(session_id):
        state = session_store.get_state(session_id)
    else:
        state = belief_engine.initial_state([mid])

    # ── Stage 1: Evidence Engine ─────────────────────────────────────────────
    ev: EvidenceResult = evidence_engine.run(
        a=event.a,
        b=event.b,
        student_answer=event.answer,
        evidence_weights=weights,
    )

    # ── Stage 2: Belief Engine ───────────────────────────────────────────────
    # Fold the newly captured evidence directly into our state object
    state = belief_engine.update(state, ev.vector, mid)

    # Save the mutated state directly back into our isolated session memory store
    session_store.save_state(session_id, state)

    # Normalize and detect dominant misconceptions against the accumulated session
    normed: dict[str, float] = belief_engine.normalize(state, _max_weight(weights))
    top: str | None = belief_engine.dominant(normed, threshold)

    # ── Stage 3: Policy Engine ───────────────────────────────────────────────
    pr: PolicyResult = policy_engine.select(top, policies)

    return DiagnosisResult(
        belief_vector=normed,
        top_misconception=top,
        policy=pr.policy_id,
        policy_message=pr.message,
        explanation=ev.explanation,
        signals=ev.signals,
    )
