"""
tests/test_fraction.py
Phase 9: pytest suite

Coverage
--------
A. Evidence detection
   A1 — classic misconception fires both signals
   A2 — correct answer fires no signals
   A3 — only numerator summed (partial)
   A4 — only denominator summed (partial)
   A5 — build_vector maps signals to curriculum weights
   A6 — build_vector ignores unrecognised signals

B. Belief normalisation
   B1 — initial state is all zeros
   B2 — update with full evidence vector
   B3 — update with empty evidence vector leaves score unchanged
   B4 — normalised score is capped at 1.0 regardless of excess accumulation
   B5 — normalised score is 0.0 when no evidence observed
   B6 — dominant returns misconception id when above threshold
   B7 — dominant returns None when below threshold
   B8 — dominant returns None for empty scores

C. Policy selection
   C1 — diagnosed misconception → CONCEPT_REMINDER policy
   C2 — None dominant → NO_ACTION policy
   C3 — unknown misconception id → ValueError
   C4 — PolicyResult fields match curriculum values

D. Deterministic replay
   D1 — replay of 1 event produces 1 entry
   D2 — belief accumulates correctly across 3 events
   D3 — verify_deterministic returns True for identical inputs
   D4 — verify_deterministic returns False when events differ between runs
   D5 — replay with all correct answers yields zero belief
   D6 — replay history is ordered (event_index == list position)

E. Runtime pipeline (integration)
   E1 — classic answer → full diagnosis JSON
   E2 — correct answer → NO_ACTION, no explanation
   E3 — HTTP POST /diagnose returns 200 for valid request
   E4 — HTTP POST /diagnose returns 422 for zero denominator
"""

import pytest
import yaml
from fastapi.testclient import TestClient

from engine.evidence import (
    Fraction,
    build_explanation,
    build_vector,
    detect_signals,
    run as evidence_run,
)
from engine.belief import (
    BeliefState,
    dominant,
    initial_state,
    normalize,
    update,
)
from engine.policy import PolicyResult, select as policy_select
from engine.runtime import DiagnosisResult, StudentEvent, run as pipeline_run
from simulator.replay import replay, verify_deterministic
from main import app, CURRICULUM


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def curriculum():
    with open("curriculum/fractions.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def weights(curriculum):
    return curriculum["misconception"]["evidence_weights"]


@pytest.fixture(scope="module")
def mid(curriculum):
    return curriculum["misconception"]["id"]


@pytest.fixture(scope="module")
def policies(curriculum):
    return [curriculum["policy"]]


@pytest.fixture(scope="module")
def threshold(curriculum):
    return curriculum["exit_condition"]["min_belief_threshold"]


@pytest.fixture(scope="module")
def max_weight(weights):
    return sum(weights.values())


# Standard operands used throughout the suite
A = Fraction(3, 4)
B = Fraction(2, 5)
MISCONCEPTION_ANSWER = Fraction(5, 9)   # classic: 3+2=5, 4+5=9
CORRECT_ANSWER       = Fraction(23, 20) # correct: 15/20 + 8/20


@pytest.fixture(scope="module")
def http_client():
    return TestClient(app)


# ═══════════════════════════════════════════════════════════════════════════════
# A — Evidence detection
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvidenceDetection:

    def test_A1_classic_misconception_fires_both_signals(self):
        """3/4 + 2/5 = 5/9 → both NUMERATORS_SUMMED and DENOMINATORS_SUMMED."""
        signals = detect_signals(A, B, MISCONCEPTION_ANSWER)
        assert "NUMERATORS_SUMMED"   in signals
        assert "DENOMINATORS_SUMMED" in signals
        assert len(signals) == 2

    def test_A2_correct_answer_fires_no_signals(self):
        """3/4 + 2/5 = 23/20 → no signals."""
        signals = detect_signals(A, B, CORRECT_ANSWER)
        assert signals == []

    def test_A3_only_numerator_summed(self):
        """Numerator == a+b but denominator is different → only NUMERATORS_SUMMED."""
        # 3+2=5 numerator, but denominator 20 != 4+5=9
        signals = detect_signals(A, B, Fraction(5, 20))
        assert signals == ["NUMERATORS_SUMMED"]

    def test_A4_only_denominator_summed(self):
        """Denominator == a+b but numerator is different → only DENOMINATORS_SUMMED."""
        # 4+5=9 denominator, but numerator 7 != 3+2=5
        signals = detect_signals(A, B, Fraction(7, 9))
        assert signals == ["DENOMINATORS_SUMMED"]

    def test_A5_build_vector_maps_weights(self, weights):
        """build_vector returns the curriculum weight for each detected signal."""
        signals = ["NUMERATORS_SUMMED", "DENOMINATORS_SUMMED"]
        vector = build_vector(signals, weights)
        assert vector["NUMERATORS_SUMMED"]   == pytest.approx(0.6)
        assert vector["DENOMINATORS_SUMMED"] == pytest.approx(0.4)

    def test_A6_build_vector_ignores_unknown_signals(self, weights):
        """Unrecognised signal ids are silently dropped from the vector."""
        vector = build_vector(["NUMERATORS_SUMMED", "UNKNOWN_SIGNAL"], weights)
        assert "UNKNOWN_SIGNAL" not in vector
        assert "NUMERATORS_SUMMED" in vector


# ═══════════════════════════════════════════════════════════════════════════════
# B — Belief normalisation
# ═══════════════════════════════════════════════════════════════════════════════

class TestBeliefNormalisation:

    def test_B1_initial_state_is_zero(self, mid):
        state = initial_state([mid])
        assert state.scores[mid] == 0.0
        assert state.observation_count == 0

    def test_B2_update_with_full_vector(self, mid, weights):
        state = initial_state([mid])
        full_vector = dict(weights)          # both signals
        state = update(state, full_vector, mid)
        assert state.scores[mid] == pytest.approx(sum(weights.values()))
        assert state.observation_count == 1

    def test_B3_update_with_empty_vector_does_not_change_score(self, mid):
        state = initial_state([mid])
        state = update(state, {}, mid)
        assert state.scores[mid] == 0.0
        assert state.observation_count == 1   # count still increments

    def test_B4_normalised_score_capped_at_1(self, mid, weights, max_weight):
        """Accumulating more weight than the ceiling must not exceed 1.0."""
        state = initial_state([mid])
        for _ in range(5):                   # 5 perfect observations
            state = update(state, dict(weights), mid)
        normed = normalize(state, max_weight)
        assert normed[mid] == pytest.approx(1.0)

    def test_B5_normalised_score_zero_before_observations(self, mid, max_weight):
        state = initial_state([mid])
        normed = normalize(state, max_weight)
        assert normed[mid] == pytest.approx(0.0)

    def test_B6_dominant_returns_id_above_threshold(self, threshold):
        scores = {"SOME_MISCONCEPTION": 0.8}
        result = dominant(scores, threshold)
        assert result == "SOME_MISCONCEPTION"

    def test_B7_dominant_returns_none_below_threshold(self, threshold):
        scores = {"SOME_MISCONCEPTION": threshold - 0.01}
        result = dominant(scores, threshold)
        assert result is None

    def test_B8_dominant_returns_none_for_empty_scores(self, threshold):
        assert dominant({}, threshold) is None


# ═══════════════════════════════════════════════════════════════════════════════
# C — Policy selection
# ═══════════════════════════════════════════════════════════════════════════════

class TestPolicySelection:

    def test_C1_diagnosed_misconception_returns_concept_reminder(self, mid, policies):
        result = policy_select(mid, policies)
        assert result.policy_id == "CONCEPT_REMINDER"

    def test_C2_none_dominant_returns_no_action(self, policies):
        result = policy_select(None, policies)
        assert result.policy_id == "NO_ACTION"
        assert result.triggered_by is None

    def test_C3_unknown_misconception_raises_value_error(self, policies):
        with pytest.raises(ValueError, match="No policy found"):
            policy_select("NONEXISTENT_MISCONCEPTION", policies)

    def test_C4_policy_result_fields_match_curriculum(self, mid, policies, curriculum):
        result = policy_select(mid, policies)
        assert result.triggered_by == mid
        assert curriculum["policy"]["message"].strip() in result.message


# ═══════════════════════════════════════════════════════════════════════════════
# D — Deterministic replay
# ═══════════════════════════════════════════════════════════════════════════════

class TestDeterministicReplay:

    @pytest.fixture
    def single_event(self):
        return [StudentEvent(a=A, b=B, answer=MISCONCEPTION_ANSWER)]

    @pytest.fixture
    def three_events(self):
        return [
            StudentEvent(a=A, b=B, answer=MISCONCEPTION_ANSWER),
            StudentEvent(a=A, b=B, answer=CORRECT_ANSWER),
            StudentEvent(a=A, b=B, answer=MISCONCEPTION_ANSWER),
        ]

    def test_D1_single_event_produces_one_entry(self, single_event, curriculum):
        result = replay(single_event, curriculum)
        assert len(result.history) == 1

    def test_D2_belief_accumulates_across_three_events(self, three_events, curriculum, mid):
        """
        Event 1: misconception → 100%
        Event 2: correct       → 50%  (diluted by N=2 ceiling)
        Event 3: misconception → 67%  (2 out of 3 full observations)
        """
        result = replay(three_events, curriculum)
        h = result.history
        assert h[0].belief_scores_norm[mid] == pytest.approx(1.0)
        assert h[1].belief_scores_norm[mid] == pytest.approx(0.5)
        assert h[2].belief_scores_norm[mid] == pytest.approx(2/3, rel=1e-3)

    def test_D3_verify_deterministic_passes_for_identical_inputs(self, three_events, curriculum):
        assert verify_deterministic(three_events, curriculum) is True

    def test_D4_replay_with_only_correct_answers_yields_zero_belief(self, curriculum, mid):
        events = [
            StudentEvent(a=A, b=B, answer=CORRECT_ANSWER),
            StudentEvent(a=A, b=B, answer=CORRECT_ANSWER),
        ]
        result = replay(events, curriculum)
        for entry in result.history:
            assert entry.belief_scores_norm[mid] == pytest.approx(0.0)

    def test_D5_event_index_matches_list_position(self, three_events, curriculum):
        result = replay(three_events, curriculum)
        for i, entry in enumerate(result.history):
            assert entry.event_index == i


# ═══════════════════════════════════════════════════════════════════════════════
# E — Runtime pipeline (integration)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRuntimePipeline:

    def test_E1_classic_answer_returns_full_diagnosis(self):
        event = StudentEvent(a=A, b=B, answer=MISCONCEPTION_ANSWER)
        result = pipeline_run(event, CURRICULUM, session_id="test_E1")
        assert result.top_misconception == "NUMERATOR_DENOMINATOR_ADDITION"
        assert result.policy == "CONCEPT_REMINDER"
        assert len(result.signals) == 2
        assert len(result.explanation) == 2

    def test_E2_correct_answer_returns_no_action(self):
        event = StudentEvent(a=A, b=B, answer=CORRECT_ANSWER)
        result = pipeline_run(event, CURRICULUM, session_id="test_E2")
        assert result.top_misconception is None
        assert result.policy == "NO_ACTION"
        assert result.signals == []
        assert result.explanation == []

    def test_E3_http_diagnose_returns_200_for_valid_input(self, http_client):
        response = http_client.post("/diagnose", json={
            "session_id": "http_test_1",
            "a_numerator": 3, "a_denominator": 4,
            "b_numerator": 2, "b_denominator": 5,
            "student_numerator": 5, "student_denominator": 9,
        })
        assert response.status_code == 200
        body = response.json()
        assert "belief_vector" in body
        assert "policy" in body
        assert body["policy"] == "CONCEPT_REMINDER"

    def test_E4_http_diagnose_returns_422_for_zero_denominator(self, http_client):
        response = http_client.post("/diagnose", json={
            "session_id": "http_test_2",
            "a_numerator": 3, "a_denominator": 0,   # ← invalid
            "b_numerator": 2, "b_denominator": 5,
            "student_numerator": 5, "student_denominator": 9,
        })
        assert response.status_code == 422
