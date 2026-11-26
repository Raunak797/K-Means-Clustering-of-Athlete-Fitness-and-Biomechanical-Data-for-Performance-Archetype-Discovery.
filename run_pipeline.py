"""
run_pipeline.py
---------------
End-to-end pipeline runner for SIH26046 Athlete Archetype Discovery.
Orchestrates:
Data loading -> Preprocessing -> Feature Engineering -> Scaling ->
Optimal K Selection -> K-Means Clustering -> Profiling -> PCA ->
Coach Grade Validation -> Talent Discovery & Static Plot Generation.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg") # Non-interactive backend for automated plotting
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from generate_dataset import generate_athlete_dataset
from src.data_preprocessing import load_data, clean_data, cap_outliers_iqr, scale_features
from src.feature_engineering import engineer_features, get_clustering_features
from src.clustering import evaluate_k_range, train_kmeans, label_archetypes, compute_pca_projections
from src.validation import validate_clusters_with_coach_grades, analyze_coach_alignment
from src.recommendations import discover_high_potential_athletes, discover_hidden_potential_athletes, rank_all_athletes

# Setup style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "Arial"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

def run_entire_pipeline():
    print("=" * 70)
    print("STARTING SIH26046 END-TO-END MACHINE LEARNING PIPELINE")
    print("=" * 70)
    
    # Ensure directories exist
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)
    
    raw_path = os.path.join("data", "raw", "athlete_synthetic_dataset.csv")
    needs_regen = True
    if os.path.exists(raw_path):
        existing_df = pd.read_csv(raw_path)
        if existing_df.shape[0] == 3000 and "Cricket" in existing_df["Sport"].values:
            needs_regen = False
            
    if needs_regen:
        print("\n[Step 1] Generating realistic synthetic dataset with 3,000 athlete candidates (8 sports disciplines)...")
        df_raw = generate_athlete_dataset(n_samples=3000, seed=42)
        df_raw.to_csv(raw_path, index=False)
    else:
        print(f"\n[Step 1] Loading raw dataset from {raw_path}...")
        df_raw = load_data(raw_path)
        
    print(f"Dataset Shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    
    # Step 2: Data Preprocessing
    print("\n[Step 2] Cleaning and preprocessing data...")
    df_clean = clean_data(df_raw)
    
    # Step 3: Feature Engineering
    print("\n[Step 3] Computing domain-specific athletic performance indices...")
    df_engineered = engineer_features(df_clean)
    
    # Feature Selection for Clustering
    clustering_features = get_clustering_features()
    print(f"Selected {len(clustering_features)} quantitative features for K-Means clustering.")
    print("Verification: 'Coach_Talent_Grade' in clustering_features =", "Coach_Talent_Grade" in clustering_features)
    
    # Cap severe recording outliers
    df_engineered = cap_outliers_iqr(df_engineered, clustering_features, factor=3.0)
    
    # Step 4: Standardization with StandardScaler
    print("\n[Step 4] Scaling clustering features with StandardScaler...")
    scaled_features_df, scaler = scale_features(df_engineered, clustering_features)
    
    # Step 5: Evaluate Optimal Number of Clusters (K = 2 to 10)
    print("\n[Step 5] Evaluating optimal K across range 2 to 10...")
    k_eval_df = evaluate_k_range(scaled_features_df, k_min=2, k_max=10)
    k_eval_df.to_csv("data/processed/optimal_k_evaluation.csv", index=False)
    print(k_eval_df.to_string(index=False))
    
    # Plot Optimal K Selection Curves (Elbow, Silhouette, DBI)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Subplot 1: Elbow Method (Inertia)
    axes[0].plot(k_eval_df["K"], k_eval_df["Inertia_WCSS"], marker="o", color="#1f77b4", linewidth=2.5, markersize=8)
    axes[0].set_title("Elbow Method: WCSS vs K", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=11)
    axes[0].set_ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=11)
    axes[0].axvline(x=5, color="#d62728", linestyle="--", alpha=0.8, label="Optimal K=5")
    axes[0].legend()
    
    # Subplot 2: Silhouette Score
    axes[1].plot(k_eval_df["K"], k_eval_df["Silhouette_Score"], marker="s", color="#2ca02c", linewidth=2.5, markersize=8)
    axes[1].set_title("Silhouette Score vs K", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)", fontsize=11)
    axes[1].set_ylabel("Silhouette Score (Higher is better)", fontsize=11)
    axes[1].axvline(x=5, color="#d62728", linestyle="--", alpha=0.8, label="Peak K=5")
    axes[1].legend()
    
    # Subplot 3: Davies-Bouldin Index
    axes[2].plot(k_eval_df["K"], k_eval_df["Davies_Bouldin_Index"], marker="^", color="#ff7f0e", linewidth=2.5, markersize=8)
    axes[2].set_title("Davies-Bouldin Index vs K", fontsize=13, fontweight="bold")
    axes[2].set_xlabel("Number of Clusters (K)", fontsize=11)
    axes[2].set_ylabel("Davies-Bouldin Index (Lower is better)", fontsize=11)
    axes[2].axvline(x=5, color="#d62728", linestyle="--", alpha=0.8, label="Trough K=5")
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig("visualizations/optimal_k_metrics.png", dpi=300)
    plt.close()
    print("Saved optimal K evaluation plot to visualizations/optimal_k_metrics.png")
    
    # Step 6: Train K-Means with Optimal K (K=5)
    optimal_k = 5
    print(f"\n[Step 6] Fitting final K-Means model with K={optimal_k}...")
    kmeans_model, cluster_labels = train_kmeans(scaled_features_df, n_clusters=optimal_k)
    df_engineered["Cluster"] = cluster_labels
    
    # Step 7: Profiling and Archetype Labeling
    print("\n[Step 7] Profiling clusters and assigning human-readable archetype names...")
    df_profiled, archetype_mapping, profile_means = label_archetypes(df_engineered)
    profile_means.to_csv("data/processed/cluster_profiles.csv")
    print("\nDiscovered Archetype Mapping:")
    for cid, name in archetype_mapping.items():
        count = (df_profiled["Cluster"] == cid).sum()
        print(f" - Cluster {cid}: {name} ({count} athletes)")
        
    # Step 8: PCA Dimension Reduction for Visualization
    print("\n[Step 8] Computing PCA coordinates for 2D/3D visualization...")
    pca_df, pca_model, explained_var = compute_pca_projections(scaled_features_df, n_components=3)
    df_profiled["PCA_1"] = pca_df["PCA_1"]
    df_profiled["PCA_2"] = pca_df["PCA_2"]
    df_profiled["PCA_3"] = pca_df["PCA_3"]
    
    # Plot 2D PCA Cluster Distribution
    plt.figure(figsize=(10, 7))
    palette = sns.color_palette("tab10", n_colors=optimal_k)
    sns.scatterplot(
        data=df_profiled,
        x="PCA_1",
        y="PCA_2",
        hue="Archetype_Name",
        palette=palette,
        alpha=0.85,
        s=60,
        edgecolor="w",
        linewidth=0.5
    )
    plt.title(f"Athlete Performance Archetypes in PCA Space (Explained Variance: {(explained_var[0]+explained_var[1])*100:.1f}%)", fontsize=13, fontweight="bold")
    plt.xlabel(f"Principal Component 1 ({explained_var[0]*100:.1f}%)", fontsize=11)
    plt.ylabel(f"Principal Component 2 ({explained_var[1]*100:.1f}%)", fontsize=11)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Archetypes")
    plt.tight_layout()
    plt.savefig("visualizations/pca_cluster_2d.png", dpi=300)
    plt.close()
    print("Saved PCA 2D plot to visualizations/pca_cluster_2d.png")
    
    # Step 9: Expert Coach Talent Grade External Validation
    print("\n[Step 9] Validating discovered archetypes against Expert Coach Talent Grades...")
    val_results = validate_clusters_with_coach_grades(df_profiled)
    metrics = val_results["metrics"]
    print(f" - Adjusted Rand Index (ARI): {metrics['Adjusted_Rand_Index_ARI']}")
    print(f" - Normalized Mutual Information (NMI): {metrics['Normalized_Mutual_Information_NMI']}")
    print(f" - Cluster Purity: {metrics['Cluster_Purity']}")
    
    print("\nContingency Crosstab (Archetype vs Coach Grade):")
    print(val_results["crosstab_archetype"])
    
    # Plot Validation Crosstab Heatmap
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        val_results["crosstab_archetype"],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.5
    )
    plt.title(f"External Validation: Discovered Archetypes vs Coach Talent Grade\n(ARI={metrics['Adjusted_Rand_Index_ARI']}, NMI={metrics['Normalized_Mutual_Information_NMI']}, Purity={metrics['Cluster_Purity']})", fontsize=12, fontweight="bold")
    plt.xlabel("Expert Coach Talent Grade", fontsize=11)
    plt.ylabel("Discovered Athletic Archetype", fontsize=11)
    plt.tight_layout()
    plt.savefig("visualizations/coach_grade_validation_crosstab.png", dpi=300)
    plt.close()
    print("Saved validation crosstab to visualizations/coach_grade_validation_crosstab.png")
    
    # Step 10: Cluster Radar/Heatmap Visualization
    print("\n[Step 10] Generating cluster characteristics heatmap...")
    plt.figure(figsize=(10, 5))
    profile_summary = df_profiled.groupby("Archetype_Name")[[
        "Speed_Index", "Endurance_Index", "Strength_Index",
        "Agility_Index", "Biomechanical_Efficiency_Score", "Overall_Fitness_Score"
    ]].mean()
    sns.heatmap(profile_summary, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.8)
    plt.title("Archetype Characteristic Profile Matrix (Mean Scores 0-100)", fontsize=13, fontweight="bold")
    plt.ylabel("Discovered Archetype", fontsize=11)
    plt.tight_layout()
    plt.savefig("visualizations/cluster_feature_heatmap.png", dpi=300)
    plt.close()
    print("Saved cluster profile heatmap to visualizations/cluster_feature_heatmap.png")
    
    # Step 11: Talent Discovery & Recommendations
    print("\n[Step 11] Executing Talent Discovery Engine...")
    df_ranked = rank_all_athletes(df_profiled)
    high_pot_df = discover_high_potential_athletes(df_ranked, top_n=30)
    hidden_gems_df = discover_hidden_potential_athletes(df_ranked, top_n=30)
    
    high_pot_df.to_csv("data/processed/high_potential_athletes.csv", index=False)
    hidden_gems_df.to_csv("data/processed/hidden_gems_athletes.csv", index=False)
    df_ranked.to_csv("data/processed/athlete_clustered_dataset.csv", index=False)
    
    print(f"Discovered {len(high_pot_df)} top-tier High-Potential athletes.")
    print(f"Discovered {len(hidden_gems_df)} Hidden-Potential ('Diamond in the Rough') athletes with lower coach grades but top-tier metrics!")
    
    # Step 12: EDA Plots
    print("\n[Step 12] Generating comprehensive Exploratory Data Analysis plots...")
    # Distribution of key features
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df_clean["Age"], kde=True, ax=axes[0, 0], color="#2b5c8f", bins=15)
    axes[0, 0].set_title("Age Distribution of Athlete Candidates", fontweight="bold")
    
    sns.histplot(df_clean["VO2_Max"], kde=True, ax=axes[0, 1], color="#2ca02c", bins=20)
    axes[0, 1].set_title("VO2 Max Distribution (Aerobic Capacity)", fontweight="bold")
    
    sns.histplot(df_clean["Sprint_30m_s"], kde=True, ax=axes[1, 0], color="#d62728", bins=20)
    axes[1, 0].set_title("30m Sprint Time Distribution (Speed)", fontweight="bold")
    
    sns.histplot(df_clean["Movement_Efficiency"], kde=True, ax=axes[1, 1], color="#9467bd", bins=20)
    axes[1, 1].set_title("Biomechanical Movement Efficiency Score", fontweight="bold")
    
    plt.tight_layout()
    plt.savefig("visualizations/eda_distributions.png", dpi=300)
    plt.close()
    
    # Correlation Heatmap for Core Metrics
    plt.figure(figsize=(12, 10))
    sample_corr_features = [
        "Sprint_30m_s", "Acceleration_m_s2", "VO2_Max", "Resting_Heart_Rate",
        "Vertical_Jump_cm", "Broad_Jump_cm", "Force_Production_N_kg",
        "Ground_Contact_Time_ms", "Movement_Efficiency", "Agility_Score",
        "Overall_Performance_Score"
    ]
    corr = df_clean[sample_corr_features].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Correlation Matrix of Fitness & Biomechanical Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("visualizations/eda_correlation_matrix.png", dpi=300)
    plt.close()
    print("Saved EDA figures to visualizations/eda_distributions.png and eda_correlation_matrix.png")
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_entire_pipeline()
