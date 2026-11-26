"""
src/clustering.py
-----------------
Implements K-Means clustering, optimal K evaluation (Elbow, Silhouette,
Davies-Bouldin), cluster profiling, and dynamic performance-archetype labeling.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import joblib
import os

def evaluate_k_range(scaled_features_df, k_min=2, k_max=10, random_state=42):
    """
    Evaluates K-Means clustering across a range of K values using:
    1. Within-Cluster Sum of Squares (Inertia / WCSS) - Elbow Method
    2. Silhouette Score (measures separation and cohesion: higher is better, range [-1, 1])
    3. Davies-Bouldin Index (ratio of within-cluster scatter to between-cluster separation: lower is better)
    """
    results = []
    
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=random_state)
        cluster_labels = km.fit_predict(scaled_features_df)
        
        inertia = km.inertia_
        sil = silhouette_score(scaled_features_df, cluster_labels)
        dbi = davies_bouldin_score(scaled_features_df, cluster_labels)
        
        results.append({
            "K": k,
            "Inertia_WCSS": np.round(inertia, 2),
            "Silhouette_Score": np.round(sil, 4),
            "Davies_Bouldin_Index": np.round(dbi, 4)
        })
        
    return pd.DataFrame(results)

def train_kmeans(scaled_features_df, n_clusters=5, model_path="models/kmeans_model.pkl", random_state=42):
    """
    Trains final K-Means model with optimal K using k-means++ initialization.
    Saves model to disk.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=20, random_state=random_state)
    labels = km.fit_predict(scaled_features_df)
    joblib.dump(km, model_path)
    print(f"[Clustering] K-Means model (K={n_clusters}) saved to {model_path}")
    return km, labels

def label_archetypes(df_with_clusters, cluster_col="Cluster"):
    """
    Analyzes centroid characteristics for each cluster and assigns
    meaningful human-readable performance-archetype names based on
    actual empirical averages of Speed, Endurance, Strength, and Biomechanics.
    """
    profile_means = df_with_clusters.groupby(cluster_col)[[
        "Speed_Index", "Endurance_Index", "Strength_Index",
        "Agility_Index", "Biomechanical_Efficiency_Score", "Overall_Fitness_Score"
    ]].mean()
    
    archetype_mapping = {}
    
    for cluster_id, row in profile_means.iterrows():
        spd = row["Speed_Index"]
        end = row["Endurance_Index"]
        strg = row["Strength_Index"]
        ovr = row["Overall_Fitness_Score"]
        bio = row["Biomechanical_Efficiency_Score"]
        
        if ovr >= 78 and bio >= 75:
            name = "Elite All-Round Performers"
        elif end > 75 and end > spd and end > strg:
            name = "Aerobic Endurance Specialists"
        elif spd > 72 and spd >= end and spd >= strg:
            name = "Speed & Acceleration Specialists"
        elif strg > 70 and strg > end:
            name = "Explosive Strength & Power Athletes"
        elif ovr < 50:
            name = "Foundation / Developing Tier"
        else:
            # Fallback based on relative dominant trait
            dominant = max([("Speed", spd), ("Endurance", end), ("Strength", strg)], key=lambda x: x[1])[0]
            name = f"{dominant}-Oriented Performers"
            
        archetype_mapping[cluster_id] = name
        
    # Check if duplicate archetype names occurred (ensure distinct naming)
    seen = {}
    for cid, name in list(archetype_mapping.items()):
        if name in seen:
            seen[name] += 1
            archetype_mapping[cid] = f"{name} (Group {seen[name]})"
        else:
            seen[name] = 1
            
    df_result = df_with_clusters.copy()
    df_result["Archetype_Name"] = df_result[cluster_col].map(archetype_mapping)
    return df_result, archetype_mapping, profile_means

def compute_pca_projections(scaled_features_df, n_components=3, pca_path="models/pca_model.pkl"):
    """
    Computes 2D and 3D PCA coordinates for cluster visualization.
    """
    os.makedirs(os.path.dirname(pca_path), exist_ok=True)
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(scaled_features_df)
    joblib.dump(pca, pca_path)
    
    pca_df = pd.DataFrame(
        coords,
        columns=[f"PCA_{i+1}" for i in range(n_components)],
        index=scaled_features_df.index
    )
    explained_var = pca.explained_variance_ratio_
    print(f"[Clustering] PCA Total Explained Variance ({n_components} components): {np.sum(explained_var)*100:.2f}%")
    return pca_df, pca, explained_var
