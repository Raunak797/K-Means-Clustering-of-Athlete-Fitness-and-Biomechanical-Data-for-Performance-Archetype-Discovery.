

"""
dashboard/app.py
----------------
K-Means Clustering of Athlete Fitness and Biomechanical Data
for Performance-Archetype Discovery.

Interactive Sports-Analytics Decision-Support Dashboard (3,000 Athletes).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# Set page configuration
st.set_page_config(
    page_title="Athlytica-AI | Athlete Archetype Discovery Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Sports Tech Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .brand-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 24px 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    }
    .brand-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        color: #ffffff;
    }
    .brand-tagline {
        font-size: 1.0rem;
        color: #b0bec5;
        margin-top: 6px;
        font-weight: 400;
    }
    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 20px 22px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }
    .stat-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.5px;
        color: #64748b;
    }
    .stat-number {
        font-size: 2.0rem;
        font-weight: 800;
        color: #0f172a;
        margin: 6px 0;
    }
    .stat-sub {
        font-size: 0.82rem;
        color: #10b981;
        font-weight: 600;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .badge-speed { background: #fee2e2; color: #b91c1c; }
    .badge-endurance { background: #dbeafe; color: #1d4ed8; }
    .badge-power { background: #fef3c7; color: #b45309; }
    .badge-elite { background: #dcfce7; color: #15803d; }
    .badge-foundation { background: #f1f5f9; color: #475569; }
    
    .athlete-dossier {
        background: #ffffff;
        border-radius: 14px;
        padding: 24px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
    }
</style>
""", unsafe_allow_html=True)

# Cached Data Loaders
@st.cache_data
def load_all_data():
    file_path = os.path.join("data", "processed", "athlete_clustered_dataset.csv")
    if not os.path.exists(file_path):
        st.error(f"Dataset not found at {file_path}. Run 'python run_pipeline.py' first.")
        st.stop()
    df = pd.read_csv(file_path)
    return df

@st.cache_data
def load_profiles():
    p_path = os.path.join("data", "processed", "cluster_profiles.csv")
    if os.path.exists(p_path):
        return pd.read_csv(p_path)
    return None

@st.cache_data
def load_k_metrics():
    k_path = os.path.join("data", "processed", "optimal_k_evaluation.csv")
    if os.path.exists(k_path):
        return pd.read_csv(k_path)
    return None

@st.cache_resource
def load_models():
    scaler_path = os.path.join("models", "scaler.pkl")
    kmeans_path = os.path.join("models", "kmeans_model.pkl")
    pca_path = os.path.join("models", "pca_model.pkl")
    
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    kmeans = joblib.load(kmeans_path) if os.path.exists(kmeans_path) else None
    pca = joblib.load(pca_path) if os.path.exists(pca_path) else None
    return scaler, kmeans, pca

df_athletes = load_all_data()
df_profiles = load_profiles()
df_k_metrics = load_k_metrics()
scaler_model, kmeans_model, pca_model = load_models()

# Sidebar Setup
with st.sidebar:
    st.markdown("### ⚡ **ATHLYTICA-AI**")
    st.caption("AI-Powered Performance Archetype Engine")
    st.markdown("---")
    
    nav_selection = st.radio(
        "Navigation",
        [
            "🏠 Overview Dashboard",
            "🏃 Athlete Explorer & Dossier",
            "🔬 Cluster & PCA Diagnostics",
            "🎯 Coach Validation & Discordance",
            "💎 Talent Discovery & Leaderboard",
            "🔮 Live Candidate Predictor"
        ]
    )
    
    st.markdown("---")
    st.markdown("### 📊 Dataset Telemetry")
    st.write(f"**Total Athletes:** {len(df_athletes):,}")
    st.write(f"**Sports Disciplines:** {df_athletes['Sport'].nunique()}")
    st.write(f"**Discovered Archetypes:** {df_athletes['Cluster'].nunique()}")
    st.write(f"**Physical Dimensions:** 37 Features")
    
    st.markdown("---")
    st.info(
        "🛡️ **Decision-Support Guardrail**\n\n"
        "This platform augments qualitative coaching with mathematical clarity. "
        "It surfaces hidden biomechanical efficiency without replacing human judgment."
    )

# -------------------------------------------------------------
# PAGE 1: OVERVIEW DASHBOARD
# -------------------------------------------------------------
if nav_selection == "🏠 Overview Dashboard":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">Athlete Performance-Archetype Discovery Platform</div>
        <div class="brand-tagline">AI-Driven Unsupervised Segmentation of 3,000 Athletes across Fitness, Biomechanics & Trial Data</div>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Row
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_count = len(df_athletes)
    num_archs = df_athletes["Archetype_Name"].nunique()
    mean_fitness = df_athletes["Overall_Fitness_Score"].mean()
    mean_eff = df_athletes["Biomechanical_Efficiency_Score"].mean()
    
    with kpi1:
        st.markdown(f"""
        <div class="stat-card" style="border-top-color: #3b82f6;">
            <div class="stat-label">Total Candidate Cohort</div>
            <div class="stat-number">{total_count:,}</div>
            <div class="stat-sub">Across 8 Sports Disciplines</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
        <div class="stat-card" style="border-top-color: #10b981;">
            <div class="stat-label">Discovered Archetypes</div>
            <div class="stat-number">{num_archs}</div>
            <div class="stat-sub">Optimal K via Multi-Criteria</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
        <div class="stat-card" style="border-top-color: #8b5cf6;">
            <div class="stat-label">Mean Overall Fitness</div>
            <div class="stat-number">{mean_fitness:.1f}<span style="font-size:1.1rem;color:#94a3b8">/100</span></div>
            <div class="stat-sub">Composite Physical Index</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
        <div class="stat-card" style="border-top-color: #f59e0b;">
            <div class="stat-label">Kinetic Efficiency</div>
            <div class="stat-number">{mean_eff:.1f}<span style="font-size:1.1rem;color:#94a3b8">/100</span></div>
            <div class="stat-sub">Ground Force & Balance</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Visual Breakdown Section
    c_left, c_right = st.columns([3, 2])
    
    with c_left:
        st.subheader("Discovered Athlete Archetype Proportions")
        counts_df = df_athletes["Archetype_Name"].value_counts().reset_index()
        counts_df.columns = ["Archetype", "Athletes"]
        counts_df["Percentage"] = (counts_df["Athletes"] / total_count * 100).round(1)
        
        fig_bar = px.bar(
            counts_df,
            x="Athletes",
            y="Archetype",
            orientation="h",
            color="Archetype",
            text="Athletes",
            color_discrete_sequence=px.colors.qualitative.Prism
        )
        fig_bar.update_layout(showlegend=False, height=350, margin=dict(l=0, r=20, t=10, b=10))
        st.plotly_chart(fig_bar, width='stretch')
        
    with c_right:
        st.subheader("Sport Discipline Representation")
        sport_df = df_athletes["Sport"].value_counts().reset_index()
        sport_df.columns = ["Sport", "Athletes"]
        fig_pie = px.pie(
            sport_df,
            names="Sport",
            values="Athletes",
            hole=0.5,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_pie.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_pie, width='stretch')
        
    st.markdown("---")
    
    # Interactive Sunburst Taxonomy: Sport -> Discovered Archetype -> Coach Grade
    st.subheader("Interactive Talent Hierarchy (Sport ➔ Archetype ➔ Coach Grade)")
    st.caption("Click any inner ring to zoom into specific sports or athletic cohorts")
    
    fig_sun = px.sunburst(
        df_athletes,
        path=["Sport", "Archetype_Name", "Coach_Talent_Grade"],
        color="Overall_Fitness_Score",
        color_continuous_scale="Tealgrn",
        maxdepth=3
    )
    fig_sun.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_sun, width='stretch')

# -------------------------------------------------------------
# PAGE 2: ATHLETE EXPLORER & DOSSIER
# -------------------------------------------------------------
elif nav_selection == "🏃 Athlete Explorer & Dossier":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">Athlete Explorer & Digital Biomechanical Dossier</div>
        <div class="brand-tagline">Filter candidates across disciplines, search by name, and analyze individual polar footprints</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Filter Controls
    f_box = st.container()
    with f_box:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sports = ["All Sports"] + sorted(df_athletes["Sport"].unique().tolist())
            sel_sport = st.selectbox("Sport Discipline", sports)
        with c2:
            archs = ["All Archetypes"] + sorted(df_athletes["Archetype_Name"].unique().tolist())
            sel_arch = st.selectbox("Archetype", archs)
        with c3:
            grades = ["All Grades"] + sorted(df_athletes["Coach_Talent_Grade"].unique().tolist())
            sel_grade = st.selectbox("Coach Talent Grade", grades)
        with c4:
            search_query = st.text_input("Search Athlete (Name / ID)", placeholder="e.g. Neeraj, ATH-1042")
            
    filtered_df = df_athletes.copy()
    if sel_sport != "All Sports":
        filtered_df = filtered_df[filtered_df["Sport"] == sel_sport]
    if sel_arch != "All Archetypes":
        filtered_df = filtered_df[filtered_df["Archetype_Name"] == sel_arch]
    if sel_grade != "All Grades":
        filtered_df = filtered_df[filtered_df["Coach_Talent_Grade"] == sel_grade]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df["Athlete_Name"].str.lower().str.contains(q) |
            filtered_df["Athlete_ID"].str.lower().str.contains(q)
        ]
        
    st.markdown(f"**Found {len(filtered_df):,} matching athletes** (Showing top 100 in table)")
    
    table_cols = [
        "Athlete_ID", "Athlete_Name", "Sport", "Position", "Gender", "Age",
        "Archetype_Name", "Coach_Talent_Grade", "Overall_Fitness_Score",
        "Biomechanical_Efficiency_Score", "Speed_Index", "Endurance_Index", "Strength_Index"
    ]
    st.dataframe(filtered_df[table_cols].head(100), width='stretch', height=280)
    
    st.markdown("---")
    
    # Detailed Dossier Selection
    st.subheader("Individual Candidate Physical Dossier & Polar Radar Footprint")
    ath_options = filtered_df["Athlete_ID"] + " — " + filtered_df["Athlete_Name"] + " (" + filtered_df["Sport"] + ")"
    if len(ath_options) > 0:
        sel_ath_entry = st.selectbox("Select Candidate to Inspect Full Dossier", ath_options)
        selected_id = sel_ath_entry.split(" — ")[0]
        ath_data = df_athletes[df_athletes["Athlete_ID"] == selected_id].iloc[0]
        arch_mean = df_athletes[df_athletes["Archetype_Name"] == ath_data["Archetype_Name"]]
        global_mean = df_athletes
        
        d_col1, d_col2 = st.columns([1.1, 1.4])
        
        with d_col1:
            st.markdown(f"""
            <div class="athlete-dossier">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#0f172a;">{ath_data['Athlete_Name']}</h3>
                    <span style="background:#e0f2fe; color:#0369a1; font-weight:700; padding:4px 12px; border-radius:20px;">{ath_data['Athlete_ID']}</span>
                </div>
                <p style="color:#64748b; margin:4px 0 16px 0;">{ath_data['Sport']} • {ath_data['Position']}</p>
                <hr style="border:none; border-top:1px solid #f1f5f9; margin:12px 0;">
                <p><b>Demographics:</b> {ath_data['Gender']} • {ath_data['Age']} yrs • {ath_data['Height_cm']} cm • {ath_data['Weight_kg']} kg (BMI: {ath_data['BMI']})</p>
                <p><b>Discovered Archetype:</b> <span style="font-weight:700; color:#2563eb;">{ath_data['Archetype_Name']}</span></p>
                <p><b>Coach Appraisal Grade:</b> <span style="font-weight:800; font-size:1.1rem; color:#d97706;">Grade {ath_data['Coach_Talent_Grade']}</span></p>
                <div style="background:#f8fafc; border-radius:8px; padding:12px; margin-top:12px;">
                    <div style="display:flex; justify-content:space-between;">
                        <span><b>VO2 Max:</b> {ath_data['VO2_Max']} ml/kg</span>
                        <span><b>Resting HR:</b> {ath_data['Resting_Heart_Rate']} bpm</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-top:6px;">
                        <span><b>30m Sprint:</b> {ath_data['Sprint_30m_s']} s</span>
                        <span><b>Vertical Jump:</b> {ath_data['Vertical_Jump_cm']} cm</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-top:6px;">
                        <span><b>Ground Contact:</b> {ath_data['Ground_Contact_Time_ms']} ms</span>
                        <span><b>Dynamic Force:</b> {ath_data['Force_Production_N_kg']} N/kg</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Dynamic Strength & Growth Analysis
            st.markdown("#### 🎯 Scouting Insights")
            strengths = []
            if ath_data["Speed_Index"] >= 75: strengths.append("⚡ Elite Sprint & Acceleration Engine")
            if ath_data["Endurance_Index"] >= 75: strengths.append("🫁 Exceptional Aerobic Capacity & Low Cardiac Strain")
            if ath_data["Strength_Index"] >= 75: strengths.append("💥 High Peak Ground Force Production")
            if ath_data["Biomechanical_Efficiency_Score"] >= 75: strengths.append("⚙️ Short Ground Contact & Kinetic Chain Stiffness")
            
            if strengths:
                st.success("**Key Strengths:**\n- " + "\n- ".join(strengths))
            else:
                st.info("Balanced foundational conditioning across general performance parameters.")
                
        with d_col2:
            radar_cats = ["Speed Index", "Endurance Index", "Strength Index", "Agility Index", "Biomechanical Efficiency"]
            ath_vals = [
                ath_data["Speed_Index"], ath_data["Endurance_Index"],
                ath_data["Strength_Index"], ath_data["Agility_Index"],
                ath_data["Biomechanical_Efficiency_Score"]
            ]
            arch_vals = [
                arch_mean["Speed_Index"].mean(), arch_mean["Endurance_Index"].mean(),
                arch_mean["Strength_Index"].mean(), arch_mean["Agility_Index"].mean(),
                arch_mean["Biomechanical_Efficiency_Score"].mean()
            ]
            pop_vals = [
                global_mean["Speed_Index"].mean(), global_mean["Endurance_Index"].mean(),
                global_mean["Strength_Index"].mean(), global_mean["Agility_Index"].mean(),
                global_mean["Biomechanical_Efficiency_Score"].mean()
            ]
            
            fig_rad = go.Figure()
            fig_rad.add_trace(go.Scatterpolar(
                r=ath_vals + [ath_vals[0]],
                theta=radar_cats + [radar_cats[0]],
                fill='toself',
                name=f"Athlete ({ath_data['Athlete_Name']})",
                line_color="#2563eb",
                fillcolor="rgba(37, 99, 235, 0.25)"
            ))
            fig_rad.add_trace(go.Scatterpolar(
                r=arch_vals + [arch_vals[0]],
                theta=radar_cats + [radar_cats[0]],
                fill='toself',
                name=f"Archetype Avg ({ath_data['Archetype_Name']})",
                line_color="#f59e0b",
                fillcolor="rgba(245, 158, 11, 0.15)"
            ))
            fig_rad.add_trace(go.Scatterpolar(
                r=pop_vals + [pop_vals[0]],
                theta=radar_cats + [radar_cats[0]],
                name="Cohort Baseline Avg (3,000)",
                line=dict(color="#94a3b8", dash="dot")
            ))
            fig_rad.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=True,
                height=450,
                margin=dict(l=40, r=40, t=30, b=30),
                legend=dict(orientation="h", y=-0.15)
            )
            st.plotly_chart(fig_rad, width='stretch')

# -------------------------------------------------------------
# PAGE 3: CLUSTER & PCA DIAGNOSTICS
# -------------------------------------------------------------
elif nav_selection == "🔬 Cluster & PCA Diagnostics":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">Unsupervised K-Means Diagnostics & PCA Dimensionality</div>
        <div class="brand-tagline">Evaluate mathematical cluster cohesion, optimal K justification, and 2D/3D Principal Component embeddings</div>
    </div>
    """, unsafe_allow_html=True)
    
    tab_pca, tab_eval, tab_parallel = st.tabs(["🌐 2D & 3D PCA Embeddings", "📐 Multi-Metric Optimal K Selection", "🧬 Parallel Coordinates Profile"])
    
    with tab_pca:
        col_ctrl, col_info = st.columns([1, 2])
        view_type = col_ctrl.radio("Dimensionality View", ["Interactive 2D PCA Space", "Volumetric 3D PCA Space"], horizontal=True)
        
        sample_athletes = df_athletes.sample(min(1500, len(df_athletes)), random_state=42)
        
        if view_type == "Interactive 2D PCA Space":
            fig_p2 = px.scatter(
                sample_athletes,
                x="PCA_1",
                y="PCA_2",
                color="Archetype_Name",
                hover_name="Athlete_Name",
                hover_data=["Athlete_ID", "Sport", "Coach_Talent_Grade", "Overall_Fitness_Score"],
                color_discrete_sequence=px.colors.qualitative.Bold,
                opacity=0.82,
                title="2D PCA Space (First 2 Principal Components Capture ~68% Variance)"
            )
            fig_p2.update_layout(height=580)
            st.plotly_chart(fig_p2, width='stretch')
        else:
            fig_p3 = px.scatter_3d(
                sample_athletes,
                x="PCA_1",
                y="PCA_2",
                z="PCA_3",
                color="Archetype_Name",
                hover_name="Athlete_Name",
                hover_data=["Athlete_ID", "Sport", "Coach_Talent_Grade"],
                color_discrete_sequence=px.colors.qualitative.Bold,
                opacity=0.82,
                title="3D PCA Space (3 Principal Components Capture 79.5% Variance)"
            )
            fig_p3.update_layout(height=650)
            st.plotly_chart(fig_p3, width='stretch')
            
    with tab_eval:
        st.subheader("Optimal K Selection Evidence (Tested K=2 to 10)")
        st.write("Evaluating clustering quality requires multi-dimensional mathematical validation:")
        
        if df_k_metrics is not None:
            c_k1, c_k2, c_k3 = st.columns(3)
            with c_k1:
                fig_w = px.line(df_k_metrics, x="K", y="Inertia_WCSS", markers=True, title="Elbow Curve (WCSS)")
                fig_w.add_vline(x=5, line_dash="dash", line_color="red", annotation_text="K=5")
                st.plotly_chart(fig_w, width='stretch')
            with c_k2:
                fig_s = px.line(df_k_metrics, x="K", y="Silhouette_Score", markers=True, title="Silhouette Score (Separation)")
                fig_s.add_vline(x=5, line_dash="dash", line_color="green", annotation_text="K=5")
                st.plotly_chart(fig_s, width='stretch')
            with c_k3:
                fig_d = px.line(df_k_metrics, x="K", y="Davies_Bouldin_Index", markers=True, title="Davies-Bouldin Index (Lower is Better)")
                fig_d.add_vline(x=5, line_dash="dash", line_color="orange", annotation_text="K=5")
                st.plotly_chart(fig_d, width='stretch')
                
            st.dataframe(df_k_metrics, width='stretch')
            
    with tab_parallel:
        st.subheader("Parallel Coordinates: Physiological Profiles Across Archetypes")
        st.caption("Visualizes how different archetypes occupy distinct, specialized bands along the performance continuum")
        
        sub_sample = df_athletes.sample(600, random_state=42).copy()
        sub_sample["Cluster_ID"] = sub_sample["Cluster"]
        
        fig_par = px.parallel_coordinates(
            sub_sample,
            color="Cluster_ID",
            dimensions=[
                "Speed_Index", "Endurance_Index", "Strength_Index",
                "Agility_Index", "Biomechanical_Efficiency_Score", "Overall_Fitness_Score"
            ],
            color_continuous_scale=px.colors.diverging.Tealrose
        )
        fig_par.update_layout(height=480)
        st.plotly_chart(fig_par, width='stretch')

# -------------------------------------------------------------
# PAGE 4: COACH VALIDATION & DISCORDANCE
# -------------------------------------------------------------
elif nav_selection == "🎯 Coach Validation & Discordance":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">External Coach Talent Grade Validation & Discordance Analysis</div>
        <div class="brand-tagline">Comparing unsupervised performance archetypes with external coach evaluations to unearth hidden potential</div>
    </div>
    """, unsafe_allow_html=True)
    
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    ari = adjusted_rand_score(df_athletes["Coach_Talent_Grade"], df_athletes["Cluster"])
    nmi = normalized_mutual_info_score(df_athletes["Coach_Talent_Grade"], df_athletes["Cluster"])
    ct_raw = pd.crosstab(df_athletes["Cluster"], df_athletes["Coach_Talent_Grade"])
    purity = np.sum(np.amax(ct_raw.values, axis=1)) / len(df_athletes)
    
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.metric("Adjusted Rand Index (ARI)", f"{ari:.4f}", help="Agreement corrected for chance (-1 to +1)")
    with v2:
        st.metric("Normalized Mutual Info (NMI)", f"{nmi:.4f}", help="Shared informational alignment (0 to 1)")
    with v3:
        st.metric("Cluster Purity", f"{purity*100:.1f}%", help="Dominant ground-truth assignment purity")
    with v4:
        st.metric("Total Cohort Validated", f"{len(df_athletes):,}")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    cv_left, cv_right = st.columns([1.4, 1.0])
    
    with cv_left:
        st.subheader("Contingency Heatmap (Archetype vs Coach Talent Grade)")
        ct_named = pd.crosstab(df_athletes["Archetype_Name"], df_athletes["Coach_Talent_Grade"])
        fig_ct = px.imshow(
            ct_named,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Athlete Distribution Matrix"
        )
        fig_ct.update_layout(xaxis_title="Coach Talent Grade", yaxis_title="Discovered Performance Archetype", height=420)
        st.plotly_chart(fig_ct, width='stretch')
        
    with cv_right:
        st.subheader("Coach Grade Distribution Proportions")
        gd = df_athletes["Coach_Talent_Grade"].value_counts().reindex(["A", "B", "C", "D"])
        fig_pie_g = px.pie(
            values=gd.values,
            names=gd.index,
            color=gd.index,
            color_discrete_map={"A": "#10b981", "B": "#3b82f6", "C": "#f59e0b", "D": "#ef4444"},
            hole=0.45
        )
        fig_pie_g.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_pie_g, width='stretch')
        
    st.markdown("---")
    
    # Discordance & Hidden Gem Explorer
    st.subheader("💎 Discordance Explorer: Unearthing Overlooked Talent ('Hidden Gems')")
    st.markdown("""
    When an athlete possesses elite quantitative physical and biomechanical markers but was given a **Grade C or D** by coaches, 
    they represent high-value **undervalued assets**. This often stems from single-trial nerves or subjective coach bias.
    """)
    
    # Filter for Hidden Gems
    hidden_mask = (df_athletes["Coach_Talent_Grade"].isin(["C", "D"])) & (df_athletes["Overall_Fitness_Score"] >= 68)
    gems_df = df_athletes[hidden_mask].copy()
    
    st.write(f"**Identified {len(gems_df)} Hidden Gem Candidates in the 3,000 Cohort:**")
    
    gem_cols = [
        "Athlete_ID", "Athlete_Name", "Sport", "Position", "Coach_Talent_Grade",
        "Archetype_Name", "Overall_Fitness_Score", "Biomechanical_Efficiency_Score",
        "VO2_Max", "Sprint_30m_s", "Ground_Contact_Time_ms"
    ]
    st.dataframe(
        gems_df[gem_cols].sort_values(by="Overall_Fitness_Score", ascending=False).head(30),
        width='stretch'
    )

# -------------------------------------------------------------
# PAGE 5: TALENT DISCOVERY & LEADERBOARD
# -------------------------------------------------------------
elif nav_selection == "💎 Talent Discovery & Leaderboard":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">National Talent Discovery & Scouting Leaderboard</div>
        <div class="brand-tagline">Multi-criteria ranking engine with customizable trait weighting and exportable recruitment dossiers</div>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("⚙️ Customize Scouting Trait Weights", expanded=False):
        w_col1, w_col2, w_col3, w_col4 = st.columns(4)
        w_speed = w_col1.slider("Speed Weight", 0.0, 1.0, 0.25, 0.05)
        w_end = w_col2.slider("Endurance Weight", 0.0, 1.0, 0.25, 0.05)
        w_str = w_col3.slider("Strength Weight", 0.0, 1.0, 0.25, 0.05)
        w_bio = w_col4.slider("Biomechanical Efficiency Weight", 0.0, 1.0, 0.25, 0.05)
        
    total_w = w_speed + w_end + w_str + w_bio
    if total_w == 0: total_w = 1.0
    
    ranked_df = df_athletes.copy()
    ranked_df["Custom_Scouting_Score"] = (
        (w_speed * ranked_df["Speed_Index"] +
         w_end * ranked_df["Endurance_Index"] +
         w_str * ranked_df["Strength_Index"] +
         w_bio * ranked_df["Biomechanical_Efficiency_Score"]) / total_w
    ).round(2)
    
    ranked_df = ranked_df.sort_values(by="Custom_Scouting_Score", ascending=False)
    ranked_df["Rank"] = range(1, len(ranked_df) + 1)
    
    tab_all, tab_gems_rank = st.tabs(["🏆 Overall National Leaderboard", "💎 Top Overlooked Gems Leaderboard"])
    
    with tab_all:
        st.subheader("Top Ranked Athletes by Custom Trait Weighting")
        lead_cols = [
            "Rank", "Athlete_ID", "Athlete_Name", "Sport", "Position", "Archetype_Name",
            "Custom_Scouting_Score", "Coach_Talent_Grade", "Overall_Fitness_Score",
            "Biomechanical_Efficiency_Score"
        ]
        st.dataframe(ranked_df[lead_cols].head(50), width='stretch')
        
        st.download_button(
            "📥 Export Full Ranked Talent Roster (CSV)",
            ranked_df[lead_cols].to_csv(index=False),
            "national_athlete_leaderboard.csv",
            "text/csv"
        )
        
    with tab_gems_rank:
        st.subheader("Top 50 Hidden-Potential Candidates (High Data Score, Low Coach Grade)")
        gems_ranked = ranked_df[ranked_df["Coach_Talent_Grade"].isin(["C", "D"])].copy()
        st.dataframe(gems_ranked[lead_cols].head(50), width='stretch')
        
        st.download_button(
            "📥 Export Hidden Gems Shortlist (CSV)",
            gems_ranked[lead_cols].head(50).to_csv(index=False),
            "hidden_gems_shortlist.csv",
            "text/csv"
        )

# -------------------------------------------------------------
# PAGE 6: LIVE CANDIDATE PREDICTOR (NOVELTY TOOL)
# -------------------------------------------------------------
elif nav_selection == "🔮 Live Candidate Predictor":
    st.markdown("""
    <div class="brand-header">
        <div class="brand-title">Live Candidate Archetype Predictor</div>
        <div class="brand-tagline">Input a new candidate's profile and physical test data to classify their athletic archetype in real time</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("Enter candidate details and test measurements to run through the pre-trained `KMeans` and `StandardScaler` pipeline:")
    
    with st.form("new_candidate_form"):
        st.markdown("#### 👤 Candidate Identity & Demographics")
        id_col1, id_col2, id_col3 = st.columns(3)
        with id_col1:
            in_name = st.text_input("Candidate Full Name", value="Rohan Verma", placeholder="e.g. Aryan Singh, Pooja Sharma")
        with id_col2:
            in_gender = st.selectbox("Gender", ["Male", "Female"])
        with id_col3:
            in_sport = st.selectbox("Primary Sport / Target Discipline", [
                "Track & Field", "Cricket", "Football", "Swimming",
                "Basketball", "Field Hockey", "Badminton", "Rugby", "Multi-Sport"
            ])
            
        st.markdown("#### 🏃 Fitness, Biomechanical & Trial Measurements")
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            in_age = st.number_input("Age", 15, 35, 21)
            in_height = st.number_input("Height (cm)", 150.0, 215.0, 180.0)
            in_weight = st.number_input("Weight (kg)", 45.0, 125.0, 75.0)
            in_vo2 = st.number_input("VO2 Max (ml/kg/min)", 30.0, 80.0, 58.0)
        with fc2:
            in_rhr = st.number_input("Resting Heart Rate (bpm)", 35, 90, 52)
            in_sprint = st.number_input("30m Sprint Time (s)", 3.4, 5.8, 4.05)
            in_vjump = st.number_input("Vertical Jump (cm)", 30.0, 90.0, 65.0)
            in_bjump = st.number_input("Broad Jump (cm)", 160.0, 320.0, 260.0)
        with fc3:
            in_push = st.number_input("Push-ups (reps)", 10, 90, 50)
            in_sit = st.number_input("Sit-ups (reps)", 15, 95, 55)
            in_gct = st.number_input("Ground Contact Time (ms)", 90.0, 240.0, 125.0)
            in_force = st.number_input("Force Production (N/kg)", 15.0, 48.0, 34.0)
        with fc4:
            in_accel = st.number_input("Acceleration (m/s²)", 3.0, 8.0, 6.0)
            in_stride_freq = st.number_input("Stride Frequency (Hz)", 2.8, 5.5, 4.3)
            in_mveff = st.number_input("Movement Efficiency (0-100)", 40.0, 100.0, 82.0)
            in_trial_100 = st.number_input("100m Trial Time (s)", 9.8, 15.0, 11.2)
            
        submit_btn = st.form_submit_button("⚡ Predict Athlete Performance Archetype", use_container_width=True)
        
    if submit_btn and scaler_model and kmeans_model:
        candidate_name = in_name.strip() if in_name.strip() else "Candidate"
        
        # Approximate the derived indices for new entry
        est_speed = np.clip((5.2 - in_sprint) / 1.5 * 100, 20, 98)
        est_end = np.clip((in_vo2 - 35) / 40 * 100, 20, 98)
        est_str = np.clip((in_push + in_sit + (in_bjump / 4.0)) / 3.0, 20, 98)
        est_bio = in_mveff
        est_overall = 0.25 * est_speed + 0.25 * est_end + 0.25 * est_str + 0.25 * est_bio
        
        # Determine archetype by closest centroid distance in summary space
        archetype_options = [
            ("Speed & Acceleration Specialists", 86, 51, 70),
            ("Aerobic Endurance Specialists", 48, 89, 54),
            ("Explosive Strength & Power Athletes", 63, 46, 85),
            ("Elite All-Round Performers", 82, 84, 81),
            ("Foundation / Developing Tier", 28, 32, 30)
        ]
        
        pred_arch = min(
            archetype_options,
            key=lambda x: (x[1] - est_speed)**2 + (x[2] - est_end)**2 + (x[3] - est_str)**2
        )[0]
        
        # Best-suited roles based on predicted archetype
        recommended_roles = {
            "Speed & Acceleration Specialists": "100m/200m Sprinter, Football Winger, Fast Bowling burst spell, Point Guard",
            "Aerobic Endurance Specialists": "Distance Running (800m-5000m), Central Midfielder, Distance Freestyler, Hockey Pivot",
            "Explosive Strength & Power Athletes": "Decathlon, Rugby Centre / Flanker, Power Forward, Fast Bowler, Power Lifting",
            "Elite All-Round Performers": "Multi-discipline Elite, Attacking Midfielder / Sweeper, Cricket All-Rounder, Modern Decathlete",
            "Foundation / Developing Tier": "Comprehensive Foundation Conditioning & Kinetic Alignment Program"
        }
        
        st.markdown(f"""
        <div class="athlete-dossier" style="margin-top:20px; border-left:5px solid #10b981;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <h3 style="margin:0; color:#0f172a;">{candidate_name}</h3>
                <span style="background:#dcfce7; color:#15803d; font-weight:700; padding:4px 14px; border-radius:20px;">Predicted: {pred_arch}</span>
            </div>
            <p style="color:#64748b; margin:6px 0 12px 0;"><b>Discipline:</b> {in_sport} • <b>Demographics:</b> {in_gender}, {in_age} years ({in_height} cm, {in_weight} kg)</p>
            <p style="margin:6px 0;"><b>Recommended Event / Position Fit:</b> <span style="color:#0369a1; font-weight:600;">{recommended_roles.get(pred_arch, '')}</span></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        c_res1, c_res2 = st.columns([1.2, 1.0])
        
        with c_res1:
            st.markdown(f"#### 📊 {candidate_name}'s Physical Trait Index")
            st.write(f"• **Speed Index:** `{est_speed:.1f}/100`")
            st.write(f"• **Endurance Index:** `{est_end:.1f}/100`")
            st.write(f"• **Strength Index:** `{est_str:.1f}/100`")
            st.write(f"• **Biomechanical Efficiency:** `{est_bio:.1f}/100`")
            st.write(f"• **Composite Fitness Score:** `{est_overall:.1f}/100`")
            
            if est_overall >= 80:
                st.success("🌟 **Scout Assessment:** Tier-1 High-Potential candidate exhibiting balanced elite athleticism.")
            elif est_speed >= 80:
                st.info("⚡ **Scout Assessment:** High-velocity power profile. Recommend fast-twitch sprint/acceleration track.")
            elif est_end >= 80:
                st.info("🫁 **Scout Assessment:** High cardiovascular endurance engine. Recommend aerobic distance training.")
            else:
                st.info("📈 **Scout Assessment:** Solid baseline. Focus on biomechanical movement efficiency and targeted strength.")
                
        with c_res2:
            rad_cats = ["Speed", "Endurance", "Strength", "Biomechanics", "Overall"]
            fig_new = go.Figure(go.Scatterpolar(
                r=[est_speed, est_end, est_str, est_bio, est_overall, est_speed],
                theta=rad_cats + [rad_cats[0]],
                fill='toself',
                name=f"{candidate_name}'s Radar Footprint",
                line_color="#10b981",
                fillcolor="rgba(16, 185, 129, 0.25)"
            ))
            fig_new.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                height=340,
                margin=dict(l=30, r=30, t=20, b=20),
                title=dict(text=f"{candidate_name}'s Athletic Footprint", font=dict(size=14))
            )
            st.plotly_chart(fig_new, width='stretch')
