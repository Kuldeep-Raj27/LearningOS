from typing import List, Dict

def compute_observed_agreement(labels_list: List[Dict[str, str]]) -> float:
    """Computes the observed proportional agreement between teacher_1 and teacher_2."""
    if not labels_list:
        return 0.0
    
    agreements = sum(1 for labels in labels_list if labels.get("teacher_1") == labels.get("teacher_2"))
    return agreements / len(labels_list)

def compute_expected_agreement(labels_list: List[Dict[str, str]]) -> float:
    """Computes the expected proportional agreement by chance (p_e)."""
    if not labels_list:
        return 0.0
        
    n = len(labels_list)
    teacher_1_counts: Dict[str, int] = {}
    teacher_2_counts: Dict[str, int] = {}
    
    for labels in labels_list:
        t1 = labels.get("teacher_1")
        t2 = labels.get("teacher_2")
        teacher_1_counts[t1] = teacher_1_counts.get(t1, 0) + 1
        teacher_2_counts[t2] = teacher_2_counts.get(t2, 0) + 1
        
    categories = set(teacher_1_counts.keys()).union(teacher_2_counts.keys())
    
    p_e = 0.0
    for cat in categories:
        p_t1 = teacher_1_counts.get(cat, 0) / n
        p_t2 = teacher_2_counts.get(cat, 0) / n
        p_e += p_t1 * p_t2
        
    return p_e

def compute_kappa(p_o: float, p_e: float) -> float:
    """Computes Cohen's Kappa given observed and expected agreement."""
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)

def generate_kappa_report(labels_list: List[Dict[str, str]], output_path: str) -> str:
    """Generates the text report and writes it to output_path."""
    p_o = compute_observed_agreement(labels_list)
    p_e = compute_expected_agreement(labels_list)
    kappa = compute_kappa(p_o, p_e)
    
    interpretation = "Poor agreement"
    if kappa > 0.8: interpretation = "Almost perfect agreement between teachers"
    elif kappa > 0.6: interpretation = "Substantial agreement between teachers"
    elif kappa > 0.4: interpretation = "Moderate agreement between teachers"
    elif kappa > 0.2: interpretation = "Fair agreement between teachers"
    elif kappa > 0.0: interpretation = "Slight agreement between teachers"
    
    lines = [
        "INTER-RATER AGREEMENT REPORT",
        "",
        f"Cases: {len(labels_list)}",
        f"Observed Agreement: {p_o:.2f}",
        f"Expected Agreement: {p_e:.2f}",
        f"Cohen's Kappa: {kappa:.2f}",
        "",
        "Interpretation:",
        interpretation
    ]
    
    report_text = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report_text)
    
    return report_text
