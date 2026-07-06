import json
import os

def load_teacher_dataset(filepath: str = None) -> list:
    """Loads the empirical dataset containing teacher annotations."""
    if not filepath:
        filepath = os.path.join(os.path.dirname(__file__), "teacher_dataset.json")
    with open(filepath, 'r') as f:
        return json.load(f)

def get_teacher_consensus(labels: dict) -> str:
    """
    Returns the consensus label if teachers agree,
    otherwise returns 'NO_CONSENSUS'.
    """
    teacher_1 = labels.get("teacher_1")
    teacher_2 = labels.get("teacher_2")
    
    if teacher_1 == teacher_2:
        return teacher_1
    return "NO_CONSENSUS"
