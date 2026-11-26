"""
src/data_preprocessing.py
-------------------------
Handles data loading, missing-value imputation, duplicate removal,
outlier handling, feature scaling, and pipeline segregation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

METADATA_COLS = ["Athlete_ID", "Athlete_Name", "Gender", "Sport", "Position"]
VALIDATION_COL = "Coach_Talent_Grade"

def load_data(file_path):
    """Loads dataset from CSV path."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    """
    Cleans dataset by handling duplicates, missing values,
    and verifying schema integrity.
    """
    df_clean = df.copy()
    
    # 1. Remove duplicate athlete records if any
    initial_len = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["Athlete_ID"])
    if len(df_clean) < initial_len:
        print(f"[Preprocessing] Removed {initial_len - len(df_clean)} duplicate records.")
        
    # 2. Impute missing values
    # Numerical features imputed via median (robust to outliers)
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"[Preprocessing] Imputed {col} with median: {median_val:.2f}")
            
    # Categorical features imputed via mode
    cat_cols = df_clean.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            print(f"[Preprocessing] Imputed {col} with mode: {mode_val}")
            
    return df_clean

def cap_outliers_iqr(df, feature_cols, factor=3.0):
    """
    Clips extreme anomalous recording errors beyond 3.0 * IQR
    while preserving natural elite athletic extremes.
    """
    df_capped = df.copy()
    for col in feature_cols:
        q25 = df_capped[col].quantile(0.25)
        q75 = df_capped[col].quantile(0.75)
        iqr = q75 - q25
        lower_bound = q25 - factor * iqr
        upper_bound = q75 + factor * iqr
        df_capped[col] = np.clip(df_capped[col], lower_bound, upper_bound)
    return df_capped

def scale_features(df, feature_cols, scaler_path="models/scaler.pkl"):
    """
    Standardizes feature columns using StandardScaler (mean=0, variance=1).
    
    Why Scaling is Vital for K-Means:
    K-Means computes Euclidean distances: d(p, q) = sqrt(sum((p_i - q_i)^2)).
    If features have drastically different scales (e.g. Broad Jump ~250 cm vs 
    Stride Length ~2.0 m), the feature with the largest raw magnitude would
    completely dominate the distance calculation and distort cluster boundaries.
    StandardScaler places all features on an equal playing field.
    """
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[feature_cols])
    scaled_df = pd.DataFrame(scaled_array, columns=feature_cols, index=df.index)
    joblib.dump(scaler, scaler_path)
    print(f"[Preprocessing] StandardScaler saved to {scaler_path}")
    return scaled_df, scaler

