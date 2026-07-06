"""
engine/evidence.py
Phase 3: Evidence Engine

Responsibilities
----------------
1. detect_signals  — inspect a student answer against the problem operands
                     and return a list of observed signal ids.
2. build_vector    — map a list of signal ids to their curriculum weights,
                     producing a named evidence vector.

Design constraints
------------------
- Pure functions only; no globals, no hidden state.
- Deterministic: same inputs always produce the same output.
- No AI, no ML, no randomness.
"""

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fraction:
    """A simple immutable fraction (numerator / denominator)."""
    numerator: int
    denominator: int


@dataclass(frozen=True)
class EvidenceResult:
    """Output of the evidence engine for one student response."""
    signals: list[str]          # e.g. ["NUMERATORS_SUMMED", "DENOMINATORS_SUMMED"]
    vector: dict[str, float]    # e.g. {"NUMERATORS_SUMMED": 0.6, "DENOMINATORS_SUMMED": 0.4}
    explanation: list[str]      # human-readable reason for each detected signal


# ---------------------------------------------------------------------------
# Signal detection
# ---------------------------------------------------------------------------

def detect_signals(
    a: Fraction,
    b: Fraction,
    student_answer: Fraction,
) -> list[str]:
    """
    Compare a student's answer to what naive numerator/denominator addition
    would produce and return the list of matching signal ids.

    Parameters
    ----------
    a, b            : the two operand fractions (e.g. 3/4 and 2/5)
    student_answer  : what the student submitted (e.g. 5/9)

    Returns
    -------
    A list of signal ids chosen from:
      - "NUMERATORS_SUMMED"    student numerator == a.numerator + b.numerator
      - "DENOMINATORS_SUMMED"  student denominator == a.denominator + b.denominator
    """
    signals: list[str] = []

    if student_answer.numerator == a.numerator + b.numerator:
        signals.append("NUMERATORS_SUMMED")

    if student_answer.denominator == a.denominator + b.denominator:
        signals.append("DENOMINATORS_SUMMED")

    return signals


# ---------------------------------------------------------------------------
# Vector construction
# ---------------------------------------------------------------------------

def build_vector(
    signals: list[str],
    evidence_weights: dict[str, float],
) -> dict[str, float]:
    """
    Map detected signal ids to their curriculum weights.

    Only signals present in evidence_weights are included in the output.
    Unrecognised signals are silently skipped (they carry no weight).

    Parameters
    ----------
    signals          : list of signal ids returned by detect_signals
    evidence_weights : mapping from signal id → weight (from curriculum YAML)

    Returns
    -------
    A dict of { signal_id: weight } for every detected, recognised signal.
    """
    return {
        signal: evidence_weights[signal]
        for signal in signals
        if signal in evidence_weights
    }


# ---------------------------------------------------------------------------
# Explanation builder
# ---------------------------------------------------------------------------

def build_explanation(signals: list[str]) -> list[str]:
    """
    Return a plain-English explanation for every detected signal.

    Parameters
    ----------
    signals : list of signal ids

    Returns
    -------
    A list of explanation strings, one per signal.
    """
    _messages: dict[str, str] = {
        "NUMERATORS_SUMMED": (
            "Student numerator equals the sum of both numerators "
            "(e.g. 3 + 2 = 5), indicating numerators were added directly."
        ),
        "DENOMINATORS_SUMMED": (
            "Student denominator equals the sum of both denominators "
            "(e.g. 4 + 5 = 9), indicating denominators were added directly."
        ),
    }
    return [_messages[s] for s in signals if s in _messages]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    a: Fraction,
    b: Fraction,
    student_answer: Fraction,
    evidence_weights: dict[str, float],
) -> EvidenceResult:
    """
    Full evidence pipeline for one student response.

    Parameters
    ----------
    a, b             : operand fractions
    student_answer   : student's submitted fraction answer
    evidence_weights : signal → weight mapping from curriculum YAML

    Returns
    -------
    EvidenceResult with signals, weighted vector, and explanation.
    """
    signals = detect_signals(a, b, student_answer)
    vector = build_vector(signals, evidence_weights)
    explanation = build_explanation(signals)
    return EvidenceResult(signals=signals, vector=vector, explanation=explanation)
