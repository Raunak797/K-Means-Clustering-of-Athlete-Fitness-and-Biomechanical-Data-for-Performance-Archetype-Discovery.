"""
src/recommendations.py
----------------------
Talent Discovery & Recommendation Engine:
- Discovers High-Potential Athletes
- Discovers Hidden-Potential / Overlooked Athletes
- Computes Multi-Criteria Scouting Ranking
- Formulates Coach Decision-Support Guidance
"""

import pandas as pd
import numpy as np

def discover_high_potential_athletes(df, top_n=25):
    """
    Identifies athletes who excel across multiple physiological dimensions:
    - High Overall Fitness Score
    - High Biomechanical Efficiency Score
    - Strong trial performance
    """
    candidates = df.copy()
    
    # Filter for top quartile in fitness and high biomechanical efficiency
    fitness_thresh = candidates["Overall_Fitness_Score"].quantile(0.75)
    biomech_thresh = candidates["Biomechanical_Efficiency_Score"].quantile(0.70)
    
    high_pot = candidates[
        (candidates["Overall_Fitness_Score"] >= fitness_thresh) &
        (candidates["Biomechanical_Efficiency_Score"] >= biomech_thresh)
    ].copy()
    
    # Sort by Overall Fitness and Trial Score
    high_pot = high_pot.sort_values(
        by=["Overall_Fitness_Score", "Overall_Performance_Score", "Movement_Efficiency"],
        ascending=[False, False, False]
    )
    
    return high_pot.head(top_n)

def discover_hidden_potential_athletes(df, top_n=25):
    """
    Discovers 'Hidden Gems' / Overlooked athletes:
    Athletes whose Coach Talent Grade is C or D, but their quantitative
    cluster profile, biomechanical efficiency, or physiological indices
    indicate high performance capabilities.
    
    These athletes may have suffered from:
    - Trial-day anxiety / single-trial bad luck
    - Subjective coach bias or lack of scouting visibility
    - Raw unrefined technique masking immense biomechanical upside
    """
    candidates = df.copy()
    
    # Filter: Low coach grade (C or D) but high physiological indices
    overlooked = candidates[
        (candidates["Coach_Talent_Grade"].isin(["C", "D"])) &
        (
            (candidates["Overall_Fitness_Score"] >= 68) |
            (candidates["Biomechanical_Efficiency_Score"] >= 75) |
            (candidates["Archetype_Name"].isin([
                "Elite All-Round Performers",
                "Speed & Acceleration Specialists",
                "Aerobic Endurance Specialists",
                "Explosive Strength & Power Athletes"
            ]))
        )
    ].copy()
    
    # Compute an 'Opportunity Gap' metric (how much data exceeds coach grade)
    # Numerical grade: A=4, B=3, C=2, D=1
    grade_map = {"A": 4, "B": 3, "C": 2, "D": 1}
    overlooked["Grade_Numeric"] = overlooked["Coach_Talent_Grade"].map(grade_map)
    overlooked["Potential_Index"] = overlooked["Overall_Fitness_Score"] / 25.0
    overlooked["Opportunity_Gap"] = overlooked["Potential_Index"] - overlooked["Grade_Numeric"]
    
    overlooked = overlooked.sort_values(by="Opportunity_Gap", ascending=False)
    return overlooked.head(top_n)

def rank_all_athletes(df):
    """
    Produces a holistic scouting leaderboard sorted by multi-criteria athletic score.
    """
    ranked = df.copy()
    ranked["Scouting_Score"] = (
        0.30 * ranked["Overall_Fitness_Score"] +
        0.25 * ranked["Biomechanical_Efficiency_Score"] +
        0.25 * ranked["Overall_Performance_Score"] +
        0.20 * ranked["Movement_Efficiency"]
    ).round(2)
    
    ranked = ranked.sort_values(by="Scouting_Score", ascending=False)
    ranked["Rank"] = range(1, len(ranked) + 1)
    return ranked

