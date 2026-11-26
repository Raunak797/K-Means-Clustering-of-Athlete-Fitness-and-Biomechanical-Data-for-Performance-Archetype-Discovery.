# SIH26046 — K-Means Clustering of Athlete Fitness and Biomechanical Data for Performance-Archetype Discovery

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red.svg)
![Status](https://img.shields.io/badge/Hackathon-SIH%202026-brightgreen.svg)
![Dataset](https://img.shields.io/badge/Cohort_Size-3%2C000_Athletes-teal.svg)

An end-to-end Machine Learning decision-support platform designed to discover objective athlete performance archetypes from multidimensional fitness, biomechanical, and trial-performance data across **3,000 athletes** using unsupervised **K-Means Clustering**, validated against expert coach talent appraisals.

---

## 📌 Problem Overview & Motivation

In traditional sports scouting and grassroots talent identification, athletes are predominantly evaluated through manual, subjective coach appraisals and isolated trial-day drills. This manual paradigm suffers from:
1. **Coach Subjectivity & Recency Bias:** High-variance human judgments influenced by single-day impressions or preconceived notions.
2. **Hidden Biomechanical Talent Overlooked:** Raw athletes with elite physiological engines and ground force efficiency are frequently written off if their trial technique is unrefined.
3. **One-Dimensional Talent Grades:** Single letter grades ($A, B, C, D$) fail to communicate an athlete's specialized archetype (e.g., whether they are an explosive power athlete vs. an aerobic endurance engine).

### Proposed Solution
Our system ingests 37 quantitative physiological, biomechanical, and trial metrics across **3,000 athlete candidates**, standardizes the feature manifold, identifies the optimal cluster partition using rigorous multi-index criteria (Elbow WCSS, Silhouette Score, and Davies-Bouldin Index), derives interpretable athletic archetypes, and objectively validates these archetypes against external coach talent grades without data leakage.

---

## 🏗️ System Architecture

```text
SIH26046/
│
├── data/
│   ├── raw/
│   │   └── athlete_synthetic_dataset.csv     <- 3,000 Candidate Records (Fitness, Biomechanics, Trials)
│   └── processed/
│       ├── athlete_clustered_dataset.csv     <- Final Clustered, Ranked, and Archetype-Labeled Data (3,000)
│       ├── optimal_k_evaluation.csv          <- WCSS, Silhouette & DBI Diagnostics for K=2..10
│       ├── cluster_profiles.csv              <- Centroid Mean Profile Matrix
│       ├── high_potential_athletes.csv       <- Surfaced High-Potential Talents
│       └── hidden_gems_athletes.csv          <- Overlooked Athletes with Elite Upside
│
├── notebooks/
│   └── athlete_clustering.ipynb              <- Interactive Step-by-Step Jupyter Notebook
│
├── src/
│   ├── data_preprocessing.py                 <- Missing Imputation, Deduplication, IQR Outlier Capping & Scaling
│   ├── feature_engineering.py                <- 6 Domain-Specific Exercise Physiology Indices
│   ├── clustering.py                         <- K-Means++, Optimal K Grid, Centroid Profiling, PCA (2D/3D)
│   ├── validation.py                         <- ARI, NMI, Cluster Purity & Crosstab Heatmaps
│   └── recommendations.py                    <- Talent Discovery Engine & Scouting Leaderboard
│
├── dashboard/
│   └── app.py                                <- 6-Page Streamlit Production Interactive UI
│
├── models/
│   ├── kmeans_model.pkl                      <- Fitted Scikit-Learn KMeans Model
│   ├── scaler.pkl                            <- Fitted StandardScaler
│   └── pca_model.pkl                         <- Fitted PCA Dimensionality Reducer
│
├── visualizations/                           <- High-Resolution Static Visual Plots
│   ├── optimal_k_metrics.png                 <- Elbow, Silhouette & DBI Graphs
│   ├── pca_cluster_2d.png                    <- 2D PCA Archetype Scatter
│   ├── coach_grade_validation_crosstab.png   <- Archetype vs Coach Grade Heatmap
│   ├── cluster_feature_heatmap.png           <- Centroid Characteristic Matrix
│   ├── eda_distributions.png                 <- Key Physical Metric Histograms
│   └── eda_correlation_matrix.png            <- Biomechanical Correlation Heatmap
│
├── generate_dataset.py                       <- Realistic Synthetic Data Generator (3,000 records)
├── run_pipeline.py                           <- Single-Click Automated ML Pipeline Runner
├── requirements.txt                          <- Python Dependency Manifest
└── README.md                                 <- Comprehensive Documentation
```

---

## ⚡ Quick Start & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Automated Pipeline
```bash
python run_pipeline.py
```
*Executes data generation for 3,000 athletes, preprocessing, feature engineering, optimal K evaluation, K-Means clustering, PCA projection, coach grade validation, talent discovery, and updates all models and plots.*

### 3. Launch the Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔬 Discovered Performance Archetypes (3,000 Athletes Cohort)

Based on multi-criteria optimal K evaluation ($K=5$):

| Cluster ID | Discovered Archetype Name | Athlete Count | Dominant Characteristics | Representative Positions / Disciplines |
| :--- | :--- | :--- | :--- | :--- |
| **Cluster 0** | **Elite All-Round Performers** | 550 (18.3%) | Peak composite fitness, exceptional movement efficiency (93%), balanced strength/speed | High-caliber multi-discipline athletes, modern sweepers, attacking pivots |
| **Cluster 1** | **Aerobic Endurance Specialists** | 644 (21.5%) | High VO2 Max (68+), Low RHR (44 bpm), Long ground contact times | Mid-distance runners, Central midfielders, Fullbacks |
| **Cluster 2** | **Foundation / Developing Tier** | 539 (18.0%) | Moderate cardiovascular endurance, higher sprint times, lower balance scores | Grassroots candidates requiring foundational physical conditioning |
| **Cluster 3** | **Speed & Acceleration Specialists** | 672 (22.4%) | Minimal ground contact time (108 ms), Sub-3.9s 30m sprint, Fast stride frequency (4.65 Hz) | 100m/200m sprinters, Wingers, Point guards |
| **Cluster 4** | **Explosive Strength & Power Athletes** | 595 (19.8%) | High force production (39 N/kg), Massive broad jump (285 cm), Strong push-ups | Decathletes, Power forwards, Rugby centres |

---

## 🎯 Validation with Expert Coach Talent Grades

To ensure genuine unsupervised integrity, **`Coach_Talent_Grade` was strictly excluded from clustering and feature engineering**.

### External Validation Results:
- **Adjusted Rand Index (ARI):** `0.3872` (Strong concordance above chance)
- **Normalized Mutual Information (NMI):** `0.5026` (Demonstrates substantial mutual information transfer)
- **Cluster Purity:** `74.67%`

### Contingency Crosstab (Clusters vs Coach Grades)
```
Discovered Archetype                   Grade A    Grade B    Grade C    Grade D
─────────────────────────────────────────────────────────────────────────────
Aerobic Endurance Specialists             5         456        175          8
Elite All-Round Performers              521           3         20          6  <-- Hidden Gems!
Explosive Strength & Power Athletes       0         299        286         10
Foundation / Developing Tier              9          28          1        501
Speed & Acceleration Specialists        171         463         25         13
```

---

## 🖥️ Interactive 6-Page Streamlit Dashboard Features

1. **🏠 Overview Dashboard:** KPI stat tiles, archetype proportions, sports distribution pie chart, and an interactive **Sunburst Talent Taxonomy** (`Sport` $\rightarrow$ `Archetype` $\rightarrow$ `Coach Grade`).
2. **🏃 Athlete Explorer & Dossier:** Instant search by athlete name/ID, multi-discipline filters, and a **dual polar radar footprint** comparing the individual athlete against both their archetype average and the 3,000 national population baseline.
3. **🔬 Cluster & PCA Diagnostics:** Interactive **2D & 3D PCA scatter plots**, Optimal $K$ curves (Elbow, Silhouette, DBI), and an interactive **Parallel Coordinates Plot**.
4. **🎯 Coach Validation & Discordance:** Contingency matrix heatmap, coach grade distributions, and the **Discordance Explorer** to unearth undervalued talent.
5. **💎 Talent Discovery & Leaderboard:** Custom trait weighting sliders (Speed, Strength, Endurance, Biomechanics), shortlists for **High-Potential** and **Hidden Gems**, and single-click CSV export.
6. **🔮 Live Candidate Predictor (Novelty Tool):** Interactive input form for coaches to enter candidate identity (Name, Gender, Target Sport) and physical test values to receive an instantaneous personalized athletic dossier, predicted performance archetype, and polar radar footprint.

---

## ⚖️ Ethics & Decision Support Disclaimer
This system functions strictly as a **decision-support platform** for sports federations, academies, and coaches. It does not replace qualitative human evaluation, tactical vision, or coach judgment, but acts as an objective, bias-mitigating lens for grassroots talent discovery.

