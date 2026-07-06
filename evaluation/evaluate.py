import json
import os
import sys
import yaml

# Add project root to sys.path so we can import engine modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from engine.runtime import run, StudentEvent
from engine.evidence import Fraction
import engine.session_store as session_store
import metrics
import report

def load_dataset(filepath: str) -> list:
    with open(filepath, 'r') as f:
        return json.load(f)

def load_curriculum(filepath: str) -> dict:
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def run_evaluation_pass(dataset: list, curriculum: dict) -> list:
    """Runs a full pass over the dataset and returns predictions."""
    predictions = []
    
    for case in dataset:
        case_id = case["id"]
        # Reset session store for this case
        session_store.clear_state(case_id)
        
        problem = case["problem"]
        a_frac = Fraction(problem["a"]["num"], problem["a"]["den"])
        b_frac = Fraction(problem["b"]["num"], problem["b"]["den"])
        
        final_result = None
        for event_data in case["events"]:
            ans_frac = Fraction(event_data["answer"]["num"], event_data["answer"]["den"])
            event = StudentEvent(a=a_frac, b=b_frac, answer=ans_frac)
            # Replay event
            final_result = run(event, curriculum, session_id=case_id)
            
        # Collect prediction from the final state of the sequence
        if final_result:
             predictions.append({
                 "case_id": case_id,
                 "misconception": final_result.top_misconception,
                 "policy": final_result.policy,
                 "belief_vector": final_result.belief_vector,
                 "explanation": final_result.explanation,
                 "signals": final_result.signals
             })
        else:
             # Should not happen if events are present
             predictions.append({
                 "case_id": case_id,
                 "misconception": None,
                 "policy": "NO_ACTION",
                 "belief_vector": {},
                 "explanation": [],
                 "signals": []
             })
             
    return predictions

def main():
    print("Running Evaluation...\n")
    
    dataset_path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    curriculum_path = os.path.join(os.path.dirname(__file__), "..", "curriculum", "fractions.yaml")
    
    dataset = load_dataset(dataset_path)
    curriculum = load_curriculum(curriculum_path)
    
    # Extract expected labels for metrics
    ground_truth = []
    for case in dataset:
        ground_truth.append({
            "case_id": case["id"],
            "misconception": case["expected"]["misconception"],
            "policy": case["expected"]["policy"]
        })
        
    # Execution A
    predictions_a = run_evaluation_pass(dataset, curriculum)
    
    # Execution B for determinism check
    predictions_b = run_evaluation_pass(dataset, curriculum)
    
    # Compute metrics
    accuracy = metrics.compute_accuracy(predictions_a, ground_truth)
    conf_matrix = metrics.compute_confusion_matrix(predictions_a, ground_truth)
    failures = metrics.classify_failures(predictions_a, ground_truth)
    is_deterministic = metrics.check_determinism(predictions_a, predictions_b)
    
    total_samples = len(dataset)
    correct = sum(1 for pred, truth in zip(predictions_a, ground_truth) 
                  if pred["policy"] == truth["policy"] and pred["misconception"] == truth["misconception"])
    incorrect = total_samples - correct
    
    # Generate and print report
    eval_report = report.generate_report(
        total_samples=total_samples,
        correct=correct,
        incorrect=incorrect,
        accuracy=accuracy,
        confusion_matrix=conf_matrix,
        failures=failures,
        is_deterministic=is_deterministic
    )
    
    print(eval_report)

if __name__ == "__main__":
    main()
