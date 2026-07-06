from typing import Dict, Any, List

def generate_report(
    total_samples: int,
    correct: int,
    incorrect: int,
    accuracy: float,
    confusion_matrix: Dict[str, Dict[str, int]],
    failures: List[Dict[str, Any]],
    is_deterministic: bool
) -> str:
    """Generates a clean, human-readable evaluation report."""
    
    report_lines = []
    report_lines.append("====================================")
    report_lines.append("LOS EVALUATION REPORT")
    report_lines.append("====================================")
    report_lines.append(f"\nSamples: {total_samples}")
    report_lines.append(f"\nCorrect: {correct}")
    report_lines.append(f"Incorrect: {incorrect}")
    report_lines.append(f"\nAccuracy: {accuracy:.0f}%")
    report_lines.append("\n------------------------------------")
    report_lines.append("\nCONFUSION MATRIX\n")
    
    # Initialize requested keys
    display_counts = {
        "ADD_DENOM": {"correct": 0, "wrong": 0},
        "NUM_ONLY": {"correct": 0, "wrong": 0},
        "CORRECT": {"correct": 0, "wrong": 0},
        "NO_ACTION": {"correct": 0, "wrong": 0}
    }
    
    for label, counts in confusion_matrix.items():
        if label == "CONCEPT_REMINDER":
            display_counts["ADD_DENOM"]["correct"] += counts["correct"]
            display_counts["ADD_DENOM"]["wrong"] += counts["wrong"]
        elif label in display_counts:
            display_counts[label]["correct"] += counts["correct"]
            display_counts[label]["wrong"] += counts["wrong"]
        else:
            display_counts[label] = counts
            
    for label, counts in display_counts.items():
        padded_label = label.ljust(16)
        report_lines.append(f"{padded_label} {counts['correct']} correct / {counts['wrong']} wrong")
        
    report_lines.append("\n------------------------------------")
    report_lines.append("\nFAILURE ANALYSIS\n")
    
    if not failures:
        report_lines.append("No failures detected.")
    else:
        for failure in failures:
            expected = failure["expected"]
            predicted = failure["predicted"]
            if expected == "CONCEPT_REMINDER": expected = "ADD_DENOM"
            if predicted == "CONCEPT_REMINDER": predicted = "ADD_DENOM"
            report_lines.append(f"Case: {failure['case_id']}")
            report_lines.append(f"Expected: {expected}")
            report_lines.append(f"Predicted: {predicted}")
            report_lines.append("\nReason:")
            for reason_part in failure["failure_reason"].split(" - "):
                report_lines.append(f"- {reason_part}")
            report_lines.append("")
            
    report_lines.append("------------------------------------")
    det_status = "PASS" if is_deterministic else "FAIL: Non-deterministic replay detected"
    report_lines.append(f"\nDETERMINISM: {det_status}")
    report_lines.append("====================================")
    
    return "\n".join(report_lines)
