import pytest
import yaml
from engine.evidence import Fraction
from engine.runtime import StudentEvent, run as pipeline_run
import engine.session_store as session_store

@pytest.fixture(autouse=True)
def clean_store():
    """Clear in-memory sessions entirely between test executions."""
    session_store.SESSIONS.clear()

def test_session_accumulates_belief_incrementally():
    """Verify that multiple consecutive errors systematically scale up belief scores."""
    with open("curriculum/fractions.yaml", encoding="utf-8") as f:
        curriculum = yaml.safe_load(f)

    # Issue an event matching the naive addition misconception pattern (3/4 + 2/5 = 5/9)
    event = StudentEvent(a=Fraction(3,4), b=Fraction(2,5), answer=Fraction(5,9))
    
    # Execution 1
    res1 = pipeline_run(event, curriculum, session_id="test_learner_1")
    # Execution 2 (Belief updates on top of historical record)
    res2 = pipeline_run(event, curriculum, session_id="test_learner_1")
    
    assert session_store.has_state("test_learner_1") is True
    assert res2.belief_vector["NUMERATOR_DENOMINATOR_ADDITION"] >= res1.belief_vector["NUMERATOR_DENOMINATOR_ADDITION"]

def test_session_isolation_prevents_cross_contamination():
    """Ensure different session tokens update entirely separate vectors."""
    with open("curriculum/fractions.yaml", encoding="utf-8") as f:
        curriculum = yaml.safe_load(f)

    ev_wrong = StudentEvent(a=Fraction(3,4), b=Fraction(2,5), answer=Fraction(5,9))
    ev_correct = StudentEvent(a=Fraction(3,4), b=Fraction(2,5), answer=Fraction(23,20))

    # Learner A fails, Learner B gets it perfectly correct
    pipeline_run(ev_wrong, curriculum, session_id="student_A")
    res_B = pipeline_run(ev_correct, curriculum, session_id="student_B")

    # Assert student B's tracking was not contaminated by student A's failure
    assert res_B.top_misconception is None
