"""
engine/policy.py
Phase 5: Policy Engine

Responsibilities
----------------
1. select — given a dominant misconception id, look up the matching policy
            in the curriculum and return a PolicyResult.

Design constraints
------------------
- Pure functions only; no globals, no hidden state.
- Deterministic: same inputs always produce the same output.
- Only one policy is supported in this phase: CONCEPT_REMINDER.
"""

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyResult:
    """Output of the policy engine for one belief state evaluation."""
    policy_id: str          # e.g. "CONCEPT_REMINDER"
    message: str            # human-readable instructional text from curriculum
    triggered_by: str | None  # the misconception id that caused this policy


# ---------------------------------------------------------------------------
# Policy selection
# ---------------------------------------------------------------------------

def select(
    dominant_misconception: str | None,
    curriculum_policies: list[dict],
) -> PolicyResult:
    """
    Map a dominant misconception id to its corresponding policy.

    If dominant_misconception is None (insufficient evidence), return the
    NO_ACTION policy so callers always receive a well-formed result.

    Parameters
    ----------
    dominant_misconception : id string from belief.dominant(), or None
    curriculum_policies   : list of policy dicts from the curriculum YAML
                            Each dict must have keys: id, trigger_misconception,
                            message.

    Returns
    -------
    PolicyResult with the matched policy id, message, and triggering misconception.

    Raises
    ------
    ValueError if dominant_misconception is not None but no matching policy
    exists in the curriculum (signals a curriculum configuration error).
    """
    if dominant_misconception is None:
        return PolicyResult(
            policy_id="NO_ACTION",
            message="Insufficient evidence to diagnose a misconception yet.",
            triggered_by=None,
        )

    for policy in curriculum_policies:
        if policy.get("trigger_misconception") == dominant_misconception:
            return PolicyResult(
                policy_id=policy["id"],
                message=policy["message"].strip(),
                triggered_by=dominant_misconception,
            )

    raise ValueError(
        f"No policy found for misconception '{dominant_misconception}'. "
        "Check curriculum/fractions.yaml — every misconception must have "
        "a matching policy entry."
    )
