"""
src/feature_engineering.py
--------------------------
Calculates physiologically meaningful composite indices:
- Strength Index
- Speed Index
- Endurance Index
- Agility Index
- Biomechanical Efficiency Score
- Overall Fitness Score

Ensures ZERO data leakage (no Coach_Talent_Grade is touched).
"""

import numpy as np
import pandas as pd

def min_max_normalize(series, invert=False):
    """Normalizes series to [0, 100] scale, optionally inverting."""
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return pd.Series(50.0, index=series.index)
    if invert:
        return ((s_max - series) / (s_max - s_min)) * 100
    return ((series - s_min) / (s_max - s_min)) * 100

def engineer_features(df):
    """
    Computes domain-specific athletic performance indices
    based on exercise physiology and biomechanical principles.
    """
    df_feat = df.copy()
    
    # 1. Strength Index:
    # Combines upper body endurance (pushups), core muscular endurance (situps),
    # explosive lower-body force (broad jump), dynamic force production, and strength trial score.
    norm_pushups = min_max_normalize(df_feat["Push_Ups_reps"])
    norm_situps = min_max_normalize(df_feat["Sit_Ups_reps"])
    norm_broad = min_max_normalize(df_feat["Broad_Jump_cm"])
    norm_vert = min_max_normalize(df_feat["Vertical_Jump_cm"])
    norm_force = min_max_normalize(df_feat["Force_Production_N_kg"])
    norm_str_trial = min_max_normalize(df_feat["Strength_Trial_Score"])
    
    df_feat["Strength_Index"] = np.round(
        0.20 * norm_pushups +
        0.15 * norm_situps +
        0.20 * norm_broad +
        0.15 * norm_vert +
        0.15 * norm_force +
        0.15 * norm_str_trial,
        2
    )
    
    # 2. Speed Index:
    # Inverse of sprint times (shorter time = higher speed), combined with
    # stride frequency and horizontal acceleration capability.
    norm_sprint30 = min_max_normalize(df_feat["Sprint_30m_s"], invert=True)
    norm_sprint100 = min_max_normalize(df_feat["Trial_100m_s"], invert=True)
    norm_accel = min_max_normalize(df_feat["Acceleration_m_s2"])
    norm_stride_freq = min_max_normalize(df_feat["Stride_Frequency_Hz"])
    
    df_feat["Speed_Index"] = np.round(
        0.35 * norm_sprint30 +
        0.30 * norm_sprint100 +
        0.20 * norm_accel +
        0.15 * norm_stride_freq,
        2
    )
    
    # 3. Endurance Index:
    # Aerobic capacity (VO2 Max), cardiovascular efficiency (inverted Resting Heart Rate),
    # and continuous stamina trials.
    norm_vo2 = min_max_normalize(df_feat["VO2_Max"])
    norm_rhr = min_max_normalize(df_feat["Resting_Heart_Rate"], invert=True)
    norm_end_score = min_max_normalize(df_feat["Endurance_Score"])
    norm_end_trial = min_max_normalize(df_feat["Endurance_Trial_Score"])
    
    df_feat["Endurance_Index"] = np.round(
        0.35 * norm_vo2 +
        0.25 * norm_rhr +
        0.20 * norm_end_score +
        0.20 * norm_end_trial,
        2
    )
    
    # 4. Agility Index:
    # Multidirectional agility, neural reaction time (shorter = faster),
    # and rapid deceleration biomechanics.
    norm_agility = min_max_normalize(df_feat["Agility_Score"])
    norm_reaction = min_max_normalize(df_feat["Reaction_Time_ms"], invert=True)
    norm_decel = min_max_normalize(df_feat["Deceleration_m_s2"])
    
    df_feat["Agility_Index"] = np.round(
        0.45 * norm_agility +
        0.30 * norm_reaction +
        0.25 * norm_decel,
        2
    )
    
    # 5. Biomechanical Efficiency Score:
    # Kinetic chain effectiveness: ground contact time (shorter = stiffer spring-mass model),
    # joint stability, body balance, and overall movement efficiency.
    norm_gct = min_max_normalize(df_feat["Ground_Contact_Time_ms"], invert=True)
    norm_stab = min_max_normalize(df_feat["Joint_Stability"])
    norm_bal = min_max_normalize(df_feat["Body_Balance"])
    norm_mveff = min_max_normalize(df_feat["Movement_Efficiency"])
    
    df_feat["Biomechanical_Efficiency_Score"] = np.round(
        0.30 * norm_mveff +
        0.25 * norm_gct +
        0.25 * norm_stab +
        0.20 * norm_bal,
        2
    )
    
    # 6. Overall Fitness Score:
    # Weighted harmonic balance of all physiological & biomechanical indices.
    df_feat["Overall_Fitness_Score"] = np.round(
        0.22 * df_feat["Strength_Index"] +
        0.22 * df_feat["Speed_Index"] +
        0.22 * df_feat["Endurance_Index"] +
        0.18 * df_feat["Agility_Index"] +
        0.16 * df_feat["Biomechanical_Efficiency_Score"],
        2
    )
    
    return df_feat

def get_clustering_features():
    """
    Returns the complete list of quantitative features to be used
    exclusively for K-Means clustering.
    Notice: Coach_Talent_Grade is strictly excluded!
    """
    fitness_features = [
        "Age", "Height_cm", "Weight_kg", "BMI", "VO2_Max", "Resting_Heart_Rate",
        "Sprint_30m_s", "Vertical_Jump_cm", "Broad_Jump_cm", "Push_Ups_reps",
        "Sit_Ups_reps", "Flexibility_cm", "Reaction_Time_ms", "Endurance_Score"
    ]
    biomechanical_features = [
        "Stride_Length_m", "Stride_Frequency_Hz", "Ground_Contact_Time_ms",
        "Knee_Angle_deg", "Hip_Angle_deg", "Joint_Stability", "Body_Balance",
        "Force_Production_N_kg", "Acceleration_m_s2", "Deceleration_m_s2",
        "Movement_Efficiency"
    ]
    performance_features = [
        "Trial_100m_s", "Agility_Score", "Endurance_Trial_Score",
        "Strength_Trial_Score", "Skill_Score", "Overall_Performance_Score"
    ]
    derived_indices = [
        "Strength_Index", "Speed_Index", "Endurance_Index",
        "Agility_Index", "Biomechanical_Efficiency_Score", "Overall_Fitness_Score"
    ]
    
    return fitness_features + biomechanical_features + performance_features + derived_indices

