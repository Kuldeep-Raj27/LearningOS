from typing import List, Dict, Any

def map_policy_to_label(policy: str) -> str:
    """Maps engine policy/misconception IDs to readable consensus formats if needed."""
    if policy == "CONCEPT_REMINDER":
        return "ADD_DENOM"
    if policy == "NO_ACTION" or not policy:
        return "UNKNOWN"
    return policy

def map_misconception_to_label(misconception: str) -> str:
    if misconception == "NUMERATOR_DENOMINATOR_ADDITION":
        return "ADD_DENOM"
    return "UNKNOWN"

def analyze_discrepancies(dataset: List[Dict[str, Any]], engine_predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Analyzes mismatches between the engine prediction and teacher consensus."""
    from evaluation.empirical.annotations import get_teacher_consensus
    
    discrepancies = []
    
    for case, pred in zip(dataset, engine_predictions):
        consensus_raw = get_teacher_consensus(case["labels"])
        
        # We map teacher consensus to the simplified labels
        consensus = "UNKNOWN"
        if consensus_raw == "NUMERATOR_DENOMINATOR_ADDITION":
            consensus = "ADD_DENOM"
        elif consensus_raw == "NO_CONSENSUS":
            # If teachers disagree, we might just call it NO_CONSENSUS, 
            # engine discrepancy vs NO_CONSENSUS isn't necessarily an engine 'failure' 
            # but it is a discrepancy. We'll track it.
            consensus = "NO_CONSENSUS"
            
        # Map engine output
        engine_label = "UNKNOWN"
        if pred.get("policy") != "NO_ACTION" and pred.get("misconception"):
             engine_label = map_misconception_to_label(pred.get("misconception"))
        
        if engine_label != consensus and consensus != "NO_CONSENSUS":
            reason = "Engine failed to detect sufficient signals for " + consensus
            severity = "HIGH"
            if engine_label == "UNKNOWN":
                severity = "HIGH" # missed a known misconception
            elif consensus == "UNKNOWN":
                severity = "LOW" # engine found something teachers didn't, or noise
                reason = "Engine classified case but teachers marked as UNKNOWN"
                
            discrepancies.append({
                "case_id": case["id"],
                "consensus": consensus,
                "engine": engine_label,
                "reason": reason,
                "severity": severity
            })
            
    return discrepancies

def generate_discrepancy_report(dataset: List[Dict[str, Any]], engine_predictions: List[Dict[str, Any]], output_path: str) -> str:
    discrepancies = analyze_discrepancies(dataset, engine_predictions)
    
    lines = [
        "DISCREPANCY ANALYSIS",
        ""
    ]
    
    if not discrepancies:
        lines.append("No discrepancies found between Engine and Teacher Consensus.")
    else:
        for d in discrepancies:
            lines.append(f"Case: {d['case_id']}")
            lines.append(f"Teacher Consensus: {d['consensus']}")
            lines.append(f"Engine Prediction: {d['engine']}")
            lines.append("")
            lines.append("Reason:")
            lines.append(d['reason'])
            lines.append("")
            lines.append(f"Severity: {d['severity']}")
            lines.append("------------------------------------")
            lines.append("")
            
    report_text = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report_text)
        
    return report_text
