"""
simulator/replay.py
Phase 8: Replay Simulator

Runs a sequence of StudentEvents through the full pipeline,
accumulating belief state across events (unlike the single-event
runtime.py which resets per request).

Usage
-----
    # As a module
    from simulator.replay import replay, verify_deterministic, print_report

    # As a script
    python -m simulator.replay

Design constraints
------------------
- Pure functions: no globals, no hidden state, no I/O except print_report.
- Deterministic: running the same event list twice must produce identical output.
- No AI, no ML, no randomness.
"""

from dataclasses import dataclass, field

import yaml

import engine.evidence as evidence_engine
import engine.belief as belief_engine
import engine.policy as policy_engine
from engine.evidence import Fraction
from engine.belief import BeliefState
from engine.policy import PolicyResult
from engine.runtime import StudentEvent
from logger import log_diagnosis, LOG_PATH


# ── Data types ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ReplayEntry:
    """State snapshot after processing one StudentEvent."""
    event_index: int
    event: StudentEvent
    signals: list[str]
    evidence_vector: dict[str, float]
    belief_scores_raw: dict[str, float]    # accumulated, un-normalised
    belief_scores_norm: dict[str, float]   # normalised to [0, 1]
    top_misconception: str | None
    policy: PolicyResult
    explanation: list[str]


@dataclass
class ReplayResult:
    """Full output of a replay run."""
    history: list[ReplayEntry]
    is_deterministic: bool = True   # set by verify_deterministic


# ── Core replay ──────────────────────────────────────────────────────────────

def replay(
    events: list[StudentEvent],
    curriculum: dict,
    log_path=LOG_PATH,
) -> ReplayResult:
    """
    Process a sequence of StudentEvents, threading belief state across them.

    Parameters
    ----------
    events     : ordered list of student responses to replay
    curriculum : parsed curriculum dict (from fractions.yaml)
    log_path   : file path for research log (override in tests)

    Returns
    -------
    ReplayResult containing one ReplayEntry per event.
    """
    misconception  = curriculum["misconception"]
    mid            = misconception["id"]
    weights        = misconception["evidence_weights"]
    max_weight     = sum(weights.values())
    policies       = [curriculum["policy"]]
    threshold      = curriculum["exit_condition"]["min_belief_threshold"]

    state: BeliefState = belief_engine.initial_state([mid])
    history: list[ReplayEntry] = []

    for idx, event in enumerate(events):
        # Stage 1 — Evidence
        ev = evidence_engine.run(
            a=event.a,
            b=event.b,
            student_answer=event.answer,
            evidence_weights=weights,
        )

        # Stage 2 — Belief (accumulated across events)
        state = belief_engine.update(state, ev.vector, mid)
        normed = belief_engine.normalize(state, max_weight)
        top = belief_engine.dominant(normed, threshold)

        # Stage 3 — Policy
        pr: PolicyResult = policy_engine.select(top, policies)

        history.append(ReplayEntry(
            event_index=idx,
            event=event,
            signals=ev.signals,
            evidence_vector=ev.vector,
            belief_scores_raw=dict(state.scores),
            belief_scores_norm=normed,
            top_misconception=top,
            policy=pr,
            explanation=ev.explanation,
        ))

        # Log this event to the research log
        from engine.runtime import DiagnosisResult  # local import avoids circular
        _result = DiagnosisResult(
            belief_vector=normed,
            top_misconception=top,
            policy=pr.policy_id,
            policy_message=pr.message,
            explanation=ev.explanation,
            signals=ev.signals,
        )
        log_diagnosis(
            source="replay",
            a_num=event.a.numerator,   a_den=event.a.denominator,
            b_num=event.b.numerator,   b_den=event.b.denominator,
            ans_num=event.answer.numerator, ans_den=event.answer.denominator,
            result=_result,
            log_path=log_path,
        )

    return ReplayResult(history=history)


# ── Determinism check ────────────────────────────────────────────────────────

def verify_deterministic(events: list[StudentEvent], curriculum: dict) -> bool:
    """
    Run the same event list twice and confirm the outputs are identical.

    Parameters
    ----------
    events, curriculum : same arguments as replay()

    Returns
    -------
    True if both runs produce identical history, False otherwise.
    """
    run_a = replay(events, curriculum)
    run_b = replay(events, curriculum)

    if len(run_a.history) != len(run_b.history):
        return False

    for a, b in zip(run_a.history, run_b.history):
        if (
            a.signals            != b.signals
            or a.evidence_vector != b.evidence_vector
            or a.belief_scores_norm != b.belief_scores_norm
            or a.top_misconception  != b.top_misconception
            or a.policy.policy_id   != b.policy.policy_id
        ):
            return False

    return True


# ── Human-readable report ────────────────────────────────────────────────────

def print_report(result: ReplayResult) -> None:
    """Print a structured, readable replay report to stdout."""
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    CYAN   = "\033[36m"
    YELLOW = "\033[33m"
    GREEN  = "\033[32m"
    DIM    = "\033[2m"

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  REPLAY REPORT  —  {len(result.history)} event(s){RESET}")
    print(f"{BOLD}{'─' * 60}{RESET}")

    for entry in result.history:
        ev = entry.event
        print(f"\n{CYAN}{BOLD}Event {entry.event_index + 1}{RESET}")
        print(f"  Problem : {ev.a.numerator}/{ev.a.denominator} + "
              f"{ev.b.numerator}/{ev.b.denominator}")
        print(f"  Answer  : {ev.answer.numerator}/{ev.answer.denominator}")

        if entry.signals:
            print(f"  Signals : {', '.join(entry.signals)}")
        else:
            print(f"  Signals : {DIM}none{RESET}")

        print("  Belief  :")
        for mid, score in entry.belief_scores_norm.items():
            bar_len = int(score * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            colour = YELLOW if score >= 0.5 else DIM
            print(f"    {mid}")
            print(f"    {colour}[{bar}] {score:.0%}{RESET}")

        if entry.top_misconception:
            print(f"  Diagnosis: {YELLOW}{entry.top_misconception}{RESET}")
        else:
            print(f"  Diagnosis: {GREEN}none (below threshold){RESET}")

        print(f"  Policy  : {BOLD}{entry.policy.policy_id}{RESET}")

        if entry.explanation:
            print("  Evidence:")
            for line in entry.explanation:
                print(f"    → {DIM}{line}{RESET}")

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    det = result.is_deterministic
    mark = f"{GREEN}✓{RESET}" if det else "\033[31m✗\033[0m"
    print(f"  Deterministic: {mark}  {'PASS' if det else 'FAIL'}")
    print(f"{BOLD}{'─' * 60}{RESET}\n")


# ── Script entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    with open("curriculum/fractions.yaml", encoding="utf-8") as f:
        curriculum = yaml.safe_load(f)

    # ── Demo event sequence ──────────────────────────────────────────────────
    # Three events from a hypothetical student session:
    #   Event 1: classic misconception (5/9)
    #   Event 2: correct answer       (23/20)
    #   Event 3: classic misconception again (5/9)
    demo_events: list[StudentEvent] = [
        StudentEvent(
            a=Fraction(3, 4), b=Fraction(2, 5),
            answer=Fraction(5, 9),          # both signals fire
        ),
        StudentEvent(
            a=Fraction(3, 4), b=Fraction(2, 5),
            answer=Fraction(23, 20),         # correct — no signals
        ),
        StudentEvent(
            a=Fraction(3, 4), b=Fraction(2, 5),
            answer=Fraction(5, 9),          # misconception again
        ),
    ]

    result = replay(demo_events, curriculum)
    result.is_deterministic = verify_deterministic(demo_events, curriculum)
    print_report(result)
