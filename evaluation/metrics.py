from typing import List, Dict, Any, Tuple

def compute_accuracy(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> float:
    """Computes overall accuracy."""
    if not predictions:
        return 0.0
    correct = 0
    for pred, truth in zip(predictions, ground_truth):
        if pred["policy"] == truth["policy"] and pred["misconception"] == truth["misconception"]:
            correct += 1
    return (correct / len(predictions)) * 100

def compute_confusion_matrix(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """
    Computes confusion matrix tracking Expected -> (correct, wrong)
    where label is the policy or misconception combination. We'll simplify to policy for the report.
    Returns: { "POLICY_NAME": {"correct": X, "wrong": Y} }
    """
    matrix: Dict[str, Dict[str, int]] = {}
    
    for pred, truth in zip(predictions, ground_truth):
        expected_policy = truth["policy"]
        if expected_policy not in matrix:
            matrix[expected_policy] = {"correct": 0, "wrong": 0}
            
        if pred["policy"] == expected_policy and pred["misconception"] == truth["misconception"]:
            matrix[expected_policy]["correct"] += 1
        else:
            matrix[expected_policy]["wrong"] += 1
            
    return matrix

def classify_failures(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns structured explanations for incorrect cases."""
    failures = []
    for pred, truth in zip(predictions, ground_truth):
        if pred["policy"] != truth["policy"] or pred["misconception"] != truth["misconception"]:
            # Basic reasoning logic based on what went wrong
            reason = []
            if pred["misconception"] != truth["misconception"]:
                reason.append(f"Misconception mismatch: expected {truth['misconception']}, got {pred['misconception']}")
            if pred["policy"] != truth["policy"]:
                reason.append(f"Policy mismatch: expected {truth['policy']}, got {pred['policy']}")
            if not pred["signals"]:
                 reason.append("No matching evidence signals detected")
            
            failures.append({
                "case_id": truth["case_id"],
                "expected": truth["policy"], # As per prompt example
                "predicted": pred["policy"],
                "failure_reason": " - ".join(reason) if reason else "Unknown failure"
            })
    return failures

def check_determinism(case_runs_a: List[Dict[str, Any]], case_runs_b: List[Dict[str, Any]]) -> bool:
    """Checks if two separate runs of the same dataset yield identical results."""
    if len(case_runs_a) != len(case_runs_b):
        return False
        
    for run_a, run_b in zip(case_runs_a, case_runs_b):
        if run_a["belief_vector"] != run_b["belief_vector"]:
            return False
        if run_a["policy"] != run_b["policy"]:
            return False
        if run_a["explanation"] != run_b["explanation"]:
            return False
    return True
