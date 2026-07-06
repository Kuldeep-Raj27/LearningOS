from typing import List, Dict, Any

def compute_coverage(engine_predictions: List[Dict[str, Any]]) -> dict:
    """
    Measures how often the engine produces a valid classification.
    'Unknown' includes: NO_ACTION, None, or low-confidence states.
    """
    total_cases = len(engine_predictions)
    if total_cases == 0:
        return {"total": 0, "classified": 0, "unknown": 0, "rate": 0.0}
        
    classified = 0
    unknown = 0
    
    for pred in engine_predictions:
        policy = pred.get("policy")
        misconception = pred.get("misconception")
        
        # Consider NO_ACTION or None as unknown/unclassified
        if policy == "NO_ACTION" or not policy or not misconception:
            unknown += 1
        else:
            classified += 1
            
    rate = classified / total_cases
    return {
        "total": total_cases,
        "classified": classified,
        "unknown": unknown,
        "rate": rate
    }

def generate_coverage_report(engine_predictions: List[Dict[str, Any]], output_path: str) -> str:
    stats = compute_coverage(engine_predictions)
    
    lines = [
        "ENGINE COVERAGE REPORT",
        "",
        f"Total Cases: {stats['total']}",
        f"Classified: {stats['classified']}",
        f"Unknown: {stats['unknown']}",
        "",
        f"Coverage Rate: {stats['rate'] * 100:.0f}%"
    ]
    
    report_text = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report_text)
        
    return report_text
