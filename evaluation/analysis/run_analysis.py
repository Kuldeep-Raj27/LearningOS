import os
import sys

# Add project root to sys.path so we can import engine modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import yaml
from evaluation.empirical.annotations import load_teacher_dataset
from evaluation.analysis.agreement import generate_kappa_report
from evaluation.analysis.coverage import generate_coverage_report
from evaluation.analysis.discrepancy import generate_discrepancy_report
from engine.runtime import run, StudentEvent
from engine.evidence import Fraction
import engine.session_store as session_store

def load_curriculum(filepath: str) -> dict:
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def run_engine_on_dataset(dataset: list, curriculum: dict) -> list:
    predictions = []
    
    for case in dataset:
        case_id = case["id"]
        # Reset session store for clean run
        session_store.clear_state(case_id)
        
        problem = case["problem"]
        a_frac = Fraction(problem["a"]["num"], problem["a"]["den"])
        b_frac = Fraction(problem["b"]["num"], problem["b"]["den"])
        ans_frac = Fraction(case["student_answer"]["num"], case["student_answer"]["den"])
        
        event = StudentEvent(a=a_frac, b=b_frac, answer=ans_frac)
        result = run(event, curriculum, session_id=case_id)
        
        predictions.append({
            "case_id": case_id,
            "misconception": result.top_misconception,
            "policy": result.policy,
        })
        
    return predictions

def main():
    print("Starting Statistical Analysis Pipeline...")
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(__file__))
    dataset_path = os.path.join(base_dir, "empirical", "teacher_dataset.json")
    curriculum_path = os.path.join(base_dir, "..", "curriculum", "fractions.yaml")
    reports_dir = os.path.join(base_dir, "reports")
    
    os.makedirs(reports_dir, exist_ok=True)
    
    # 1. Load Data
    dataset = load_teacher_dataset(dataset_path)
    curriculum = load_curriculum(curriculum_path)
    
    # Extract labels for agreement
    labels_list = [case["labels"] for case in dataset]
    
    # 2. Get Engine Predictions
    engine_predictions = run_engine_on_dataset(dataset, curriculum)
    
    # 3. Compute Statistics and Generate Reports
    kappa_report_path = os.path.join(reports_dir, "kappa_report.txt")
    coverage_report_path = os.path.join(reports_dir, "coverage_report.txt")
    discrepancy_report_path = os.path.join(reports_dir, "disagreement_report.txt")
    
    kappa_text = generate_kappa_report(labels_list, kappa_report_path)
    coverage_text = generate_coverage_report(engine_predictions, coverage_report_path)
    discrepancy_text = generate_discrepancy_report(dataset, engine_predictions, discrepancy_report_path)
    
    print("\n--- Pipeline Complete. Reports Generated in evaluation/reports/ ---\n")
    print(kappa_text)
    print("\n====================================\n")
    print(coverage_text)
    print("\n====================================\n")
    print(discrepancy_text)

if __name__ == "__main__":
    main()
