"""
engine/belief.py
Phase 4: Belief Engine

Responsibilities
----------------
1. update    — accumulate a new evidence vector into the current belief state.
2. normalize — scale all belief scores to the range [0.0, 1.0].
3. dominant  — return the misconception with the highest belief score,
               or None if no score exceeds the threshold.

Design constraints
------------------
- Pure functions only; no globals, no hidden state.
- Deterministic: same inputs always produce the same output.
- No Bayesian inference, no ML, no randomness.
- BeliefState is immutable (frozen dataclass); every update returns a new one.
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BeliefState:
    """
    Snapshot of accumulated belief over all known misconceptions.

    scores      : { misconception_id: cumulative_weight }
    observation_count : how many evidence vectors have been folded in
    """
    scores: dict[str, float]
    observation_count: int = 0


# ---------------------------------------------------------------------------
# Initial state factory
# ---------------------------------------------------------------------------

def initial_state(misconception_ids: list[str]) -> BeliefState:
    """
    Build a zeroed belief state for the given misconception ids.

    Parameters
    ----------
    misconception_ids : list of misconception id strings from the curriculum

    Returns
    -------
    BeliefState with every score set to 0.0
    """
    return BeliefState(
        scores={mid: 0.0 for mid in misconception_ids},
        observation_count=0,
    )


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------

def update(
    state: BeliefState,
    evidence_vector: dict[str, float],
    misconception_id: str,
) -> BeliefState:
    """
    Fold one evidence vector into the belief state.

    The total weight from the evidence vector (sum of its values) is added
    to the score for the given misconception.

    Parameters
    ----------
    state            : current (immutable) belief state
    evidence_vector  : { signal_id: weight } from the evidence engine
    misconception_id : which misconception this evidence is attributed to

    Returns
    -------
    A new BeliefState with the updated score.
    """
    if misconception_id not in state.scores:
        raise ValueError(
            f"Unknown misconception '{misconception_id}'. "
            f"Known: {list(state.scores.keys())}"
        )

    weight_gained = sum(evidence_vector.values())
    new_scores = dict(state.scores)
    new_scores[misconception_id] = new_scores[misconception_id] + weight_gained

    return BeliefState(
        scores=new_scores,
        observation_count=state.observation_count + 1,
    )


# ---------------------------------------------------------------------------
# Normalize
# ---------------------------------------------------------------------------

def normalize(
    state: BeliefState,
    max_weight_per_observation: float,
) -> dict[str, float]:
    """
    Scale every accumulated score into [0.0, 1.0].

    The maximum possible score after N observations is
    N × max_weight_per_observation. Dividing by this ceiling gives a
    proportion that represents "how much of the available evidence has fired".

    Parameters
    ----------
    state                      : current belief state
    max_weight_per_observation : sum of all evidence weights for one
                                 misconception (from the curriculum)

    Returns
    -------
    A dict { misconception_id: normalized_score } with values in [0.0, 1.0].
    If no observations yet, all scores are 0.0.
    """
    if state.observation_count == 0:
        return {mid: 0.0 for mid in state.scores}

    ceiling = state.observation_count * max_weight_per_observation

    return {
        mid: min(score / ceiling, 1.0)
        for mid, score in state.scores.items()
    }


# ---------------------------------------------------------------------------
# Dominant misconception
# ---------------------------------------------------------------------------

def dominant(
    normalized_scores: dict[str, float],
    min_threshold: float,
) -> str | None:
    """
    Return the misconception id with the highest normalized score,
    provided it meets the minimum threshold.

    Parameters
    ----------
    normalized_scores : output of normalize()
    min_threshold     : minimum score to be considered actionable
                        (from exit_condition in curriculum YAML)

    Returns
    -------
    The misconception id string, or None if no score meets the threshold.
    """
    if not normalized_scores:
        return None

    top_id = max(normalized_scores, key=lambda k: normalized_scores[k])
    top_score = normalized_scores[top_id]

    return top_id if top_score >= min_threshold else None
