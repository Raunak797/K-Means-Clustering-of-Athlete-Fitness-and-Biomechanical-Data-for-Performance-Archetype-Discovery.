"""
src/validation.py
-----------------
Validates unsupervised K-Means clusters against external ground truth:
Expert Coach Talent Grades.

Computes:
- Crosstab between Cluster Archetype and Coach Grade
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Cluster Purity
- Discordance Analysis (Overlooked & Overrated Athletes)
"""

import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix

def compute_cluster_purity(contingency_matrix):
    """Calculates cluster purity: sum of max class counts per cluster / total samples."""
    return np.sum(np.amax(contingency_matrix, axis=1)) / np.sum(contingency_matrix)

def validate_clusters_with_coach_grades(df, cluster_col="Cluster", grade_col="Coach_Talent_Grade"):
    """
    Performs comprehensive external validation comparing unsupervised clusters
    to expert coach grade evaluations.
    """
    # 1. Crosstabulation
    crosstab_raw = pd.crosstab(df[cluster_col], df[grade_col])
    crosstab_pct = pd.crosstab(df[cluster_col], df[grade_col], normalize="index") * 100
    crosstab_pct = crosstab_pct.round(1)
    
    # Also crosstab with Archetype_Name if present
    if "Archetype_Name" in df.columns:
        crosstab_archetype = pd.crosstab(df["Archetype_Name"], df[grade_col])
    else:
        crosstab_archetype = crosstab_raw
        
    # 2. External Clustering Metrics
    ari = adjusted_rand_score(df[grade_col], df[cluster_col])
    nmi = normalized_mutual_info_score(df[grade_col], df[cluster_col])
    purity = compute_cluster_purity(crosstab_raw.values)
    
    metrics = {
        "Adjusted_Rand_Index_ARI": np.round(ari, 4),
        "Normalized_Mutual_Information_NMI": np.round(nmi, 4),
        "Cluster_Purity": np.round(purity, 4),
        "Total_Athletes_Validated": len(df)
    }
    
    return {
        "crosstab_raw": crosstab_raw,
        "crosstab_pct": crosstab_pct,
        "crosstab_archetype": crosstab_archetype,
        "metrics": metrics
    }

def analyze_coach_alignment(df):
    """
    Identifies specific insights:
    - High-performance cluster representation in Grade A
    - Foundation cluster representation in Grade D
    - Identification of candidates with discordance (hidden gems or overrated)
    """
    insights = {}
    
    # High-performing candidates who got C or D
    high_perf_mask = (df["Overall_Fitness_Score"] >= 70) & (df["Coach_Talent_Grade"].isin(["C", "D"]))
    hidden_gems_df = df[high_perf_mask].copy()
    
    # Low-performing candidates who got A or B
    low_perf_mask = (df["Overall_Fitness_Score"] < 55) & (df["Coach_Talent_Grade"].isin(["A", "B"]))
    overrated_df = df[low_perf_mask].copy()
    
    insights["num_hidden_gems"] = len(hidden_gems_df)
    insights["num_overrated"] = len(overrated_df)
    insights["hidden_gems_sample"] = hidden_gems_df[["Athlete_ID", "Sport", "Position", "Overall_Fitness_Score", "Coach_Talent_Grade"]]
    insights["overrated_sample"] = overrated_df[["Athlete_ID", "Sport", "Position", "Overall_Fitness_Score", "Coach_Talent_Grade"]]
    
    return insights

