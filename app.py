"""
Disease Prediction Platform - Explainability & Trust Layer (Productionized Streamlit Web Application)
Uses pre-trained Random Forest model pipelines from saved_models/ for real-time diagnostic
decision support with zero runtime model retraining and full feature explainability.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ---------------------------------------------------------
# Page Configuration & Theme Setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Disease Prediction & Diagnostic Support",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism Theme & Typography
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        color: #f8fafc;
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    .metric-card {
        background: rgba(15, 23, 42, 0.6);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }

    .explain-card {
        background: rgba(15, 23, 42, 0.8);
        border-left: 4px solid #a855f7;
        border-radius: 12px;
        padding: 18px;
        margin-top: 14px;
        margin-bottom: 14px;
    }

    .badge-critical {
        background-color: #ef4444;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .badge-high {
        background-color: #f97316;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .badge-moderate {
        background-color: #eab308;
        color: black;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .badge-low {
        background-color: #22c55e;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .precaution-item {
        background: rgba(51, 65, 85, 0.5);
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        border-left: 3px solid #38bdf8;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Cached Serialized Production Artifacts (No Retraining)
# ---------------------------------------------------------
SAVED_MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")

REQUIRED_ARTIFACTS = [
    "best_model.joblib",
    "all_models.joblib",
    "scaler.joblib",
    "label_encoder.joblib",
    "symptoms_list.json",
    "metrics_summary.json",
    "disease_info.json"
]

@st.cache_resource
def load_production_artifacts():
    """Load serialized model artifacts without retraining."""
    missing = [f for f in REQUIRED_ARTIFACTS if not os.path.exists(os.path.join(SAVED_MODELS_DIR, f))]
    if missing:
        return {"error": f"Missing required pipeline artifacts in 'saved_models/': {', '.join(missing)}"}
    
    try:
        best_model = joblib.load(os.path.join(SAVED_MODELS_DIR, "best_model.joblib"))
        all_models = joblib.load(os.path.join(SAVED_MODELS_DIR, "all_models.joblib"))
        scaler = joblib.load(os.path.join(SAVED_MODELS_DIR, "scaler.joblib"))
        label_encoder = joblib.load(os.path.join(SAVED_MODELS_DIR, "label_encoder.joblib"))
        
        with open(os.path.join(SAVED_MODELS_DIR, "symptoms_list.json"), "r", encoding="utf-8") as f:
            symptoms_list = json.load(f)
            
        with open(os.path.join(SAVED_MODELS_DIR, "metrics_summary.json"), "r", encoding="utf-8") as f:
            metrics_summary = json.load(f)

        with open(os.path.join(SAVED_MODELS_DIR, "disease_info.json"), "r", encoding="utf-8") as f:
            disease_info = json.load(f)

        return {
            "best_model": best_model,
            "all_models": all_models,
            "scaler": scaler,
            "label_encoder": label_encoder,
            "symptoms_list": symptoms_list,
            "metrics_summary": metrics_summary,
            "disease_info": disease_info
        }
    except Exception as e:
        return {"error": f"Failed to load or parse model artifacts: {str(e)}"}


artifacts_data = load_production_artifacts()

# Handle Missing / Corrupted Artifact Errors Gracefully
if "error" in artifacts_data:
    st.error(f"⚠️ **Model Artifact Error**: {artifacts_data['error']}")
    st.info("💡 **Resolution**: Please execute `python train_pipeline.py` in your terminal to train and serialize the model artifacts.")
    st.stop()

best_model = artifacts_data["best_model"]
all_models = artifacts_data["all_models"]
scaler = artifacts_data["scaler"]
label_encoder = artifacts_data["label_encoder"]
symptoms_list = artifacts_data["symptoms_list"]
metrics_summary = artifacts_data["metrics_summary"]
disease_info = artifacts_data["disease_info"]

# Formatted Symptom Display Labels
symptom_display_map = {s: s.replace("_", " ").title() for s in symptoms_list}
reverse_symptom_map = {v: k for k, v in symptom_display_map.items()}

# ---------------------------------------------------------
# Application Header & Hero Banner
# ---------------------------------------------------------
st.markdown("""
<div class="glass-card" style="text-align: center; border-bottom: 3px solid #38bdf8;">
    <h1 style="color: #38bdf8; font-weight: 700; margin-bottom: 8px;">🩺 Intelligent Disease Prediction Platform</h1>
    <p style="color: #94a3b8; font-size: 1.1rem; max-width: 850px; margin: 0 auto;">
        Production Decision Support System powered by a leak-free <strong>Random Forest Classifier</strong> 
        with integrated model explainability, feature importance tracking, and clinical metadata routing.
    </p>
</div>
""", unsafe_allow_html=True)

# Top Key Performance Metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Tracked Symptoms</h4><h2 style="color:#38bdf8;margin:4px 0 0 0;">134</h2></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Target Diagnoses</h4><h2 style="color:#38bdf8;margin:4px 0 0 0;">42</h2></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Model Engine</h4><h2 style="color:#22c55e;margin:4px 0 0 0;">Random Forest</h2></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Trust & Explainability</h4><h2 style="color:#a855f7;margin:4px 0 0 0;">Enabled</h2></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Controls & Symptom Presets
# ---------------------------------------------------------
st.sidebar.markdown("## ⚙️ Model & Preset Settings")

selected_model_name = st.sidebar.selectbox(
    "Select ML Inference Model",
    options=list(all_models.keys()),
    index=list(all_models.keys()).index(metrics_summary.get("best_model_name", "Random Forest")),
    help="Default is the serialized Random Forest model selected after leakage audit."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Quick Symptom Presets")

preset_selection = []
if st.sidebar.button("🫀 Cardiac Warning Preset"):
    preset_selection = ["Chest Pain", "Breathlessness", "Sweating"]
elif st.sidebar.button("🌡️ Flu / Infection Preset"):
    preset_selection = ["High Fever", "Chills", "Cough", "Headache", "Malaise"]
elif st.sidebar.button("🤢 Gastrointestinal Preset"):
    preset_selection = ["Vomiting", "Abdominal Pain", "Nausea", "Diarrhoea"]
elif st.sidebar.button("🦟 Dengue / Viral Preset"):
    preset_selection = ["Skin Rash", "High Fever", "Joint Pain", "Pain Behind The Eyes", "Back Pain"]
elif st.sidebar.button("🧹 Clear All Selections"):
    preset_selection = []

st.sidebar.markdown("---")
st.sidebar.info("""
**Production Note**: Inference executes instantly using serialized models in `saved_models/`. Zero retraining occurs at runtime.
""")

# ---------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏥 Diagnostic Triage & Prediction", 
    "📊 Model Explainability & Benchmarks", 
    "📖 Disease Knowledge Base", 
    "⚕️ Safety & Disclaimers"
])

# ---------------------------------------------------------
# TAB 1: DIAGNOSTIC TRIAGE & PREDICTION
# ---------------------------------------------------------
with tab1:
    st.markdown("### Select Patient Symptoms")
    st.write("Choose all reported symptoms from the dropdown or select quick preset chips from the sidebar:")

    if "user_symptoms" not in st.session_state:
        st.session_state["user_symptoms"] = preset_selection if preset_selection else []
    elif preset_selection:
        st.session_state["user_symptoms"] = preset_selection

    selected_display_symptoms = st.multiselect(
        "Search and select symptoms:",
        options=sorted(list(symptom_display_map.values())),
        default=st.session_state.get("user_symptoms", []),
        help="Select at least 2 symptoms for reliable model prediction."
    )

    st.markdown("<br>", unsafe_allow_html=True)
    
    col_btn1, _ = st.columns([2, 5])
    with col_btn1:
        predict_clicked = st.button("🚀 Analyze Symptoms & Predict", type="primary", use_container_width=True)

    if predict_clicked:
        # Robust Input Validation
        if len(selected_display_symptoms) == 0:
            st.info("ℹ️ **No Symptoms Selected**: Please select patient symptoms before clicking predict.")
        elif len(selected_display_symptoms) < 2:
            st.warning("⚠️ **Insufficient Symptoms**: Please select at least 2 symptoms for a reliable model prediction.")
        else:
            # Map selected display names back to raw feature strings
            raw_selected = [reverse_symptom_map[d] for d in selected_display_symptoms if d in reverse_symptom_map]
            
            # Construct binary feature vector in EXACT symptoms_list.json schema order
            input_vector = [1 if sym in raw_selected else 0 for sym in symptoms_list]
            input_df = pd.DataFrame([input_vector], columns=symptoms_list)

            chosen_pipeline = all_models[selected_model_name]
            
            # Execute inference using serialized pipeline/model
            probabilities = chosen_pipeline.predict_proba(input_df)[0]

            # Get Top 3 Predictions
            top3_idx = np.argsort(probabilities)[-3:][::-1]
            
            top_disease = label_encoder.inverse_transform([top3_idx[0]])[0]
            top_prob = probabilities[top3_idx[0]] * 100

            # Retrieve Metadata for Top Predicted Condition
            disease_meta = disease_info.get(top_disease, {
                "description": "Clinical description unavailable.",
                "precautions": ["Consult a licensed medical physician"],
                "specialist": "General Practitioner",
                "severity": "Moderate"
            })

            severity_level = disease_meta.get("severity", "Moderate")

            st.markdown("---")
            st.markdown("### 📋 Model Prediction Output")

            # Emergency Safety Alert Banner (Renamed & Safety Refined)
            if severity_level == "Critical":
                st.error(f"🚨 **URGENT EMERGENCY NOTICE**: The model output indicates symptoms consistent with a **CRITICAL** condition (**{top_disease}**). This model cannot confirm a medical emergency. **Please seek immediate emergency medical care (Call 911 / Emergency Services).**")
            elif severity_level == "High":
                st.warning(f"⚠️ **HIGH RISK ALERT**: The model output indicates symptoms consistent with **{top_disease}**. Please consult a medical professional promptly.")

            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.markdown(f"""
                <div class="glass-card">
                    <h3 style="color: #38bdf8; margin-top:0;">Top Predicted Condition</h3>
                    <h2 style="color: #ffffff; font-weight: 700; margin-bottom: 8px;">{top_disease}</h2>
                    <p><strong>Model Prediction Score:</strong> <span style="color:#22c55e; font-weight:bold; font-size:1.3rem;">{top_prob:.1f}%</span></p>
                    <p style="color:#94a3b8; font-size:0.85rem; margin-top:-6px;">
                        <em>This score represents the model's output for the supplied symptom pattern. It is not a medically validated probability of having the condition.</em>
                    </p>
                    <p><strong>Recommended Specialist:</strong> <span style="color:#38bdf8;">{disease_meta.get('specialist')}</span></p>
                    <p><strong>Risk Severity:</strong> <span class="badge-{severity_level.lower()}">{severity_level.upper()}</span></p>
                    <hr style="border-color: rgba(255,255,255,0.1);">
                    <p style="color:#cbd5e1; font-size:0.95rem;">{disease_meta.get('description')}</p>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                st.markdown("""
                <div class="glass-card">
                    <h3 style="color: #38bdf8; margin-top:0;">Top Model Predictions</h3>
                """, unsafe_allow_html=True)

                for rank, idx in enumerate(top3_idx, 1):
                    d_name = label_encoder.inverse_transform([idx])[0]
                    d_prob = probabilities[idx] * 100

                    st.markdown(f"**{rank}. {d_name}** — Model Score: `{d_prob:.1f}%`")
                    st.progress(float(min(d_prob / 100.0, 1.0)))

                st.markdown("</div>", unsafe_allow_html=True)

            # ---------------------------------------------------------
            # PREDICTION EXPLANATION & TRUST LAYER
            # ---------------------------------------------------------
            st.markdown("""
            <div class="explain-card">
                <h3 style="color: #a855f7; margin-top:0;">💡 Local Prediction Explanation & Symptom Attribution</h3>
            """, unsafe_allow_html=True)

            symptom_str_list = ", ".join([f"<strong>{d}</strong>" for d in selected_display_symptoms])
            st.markdown(f"""
            <p style="font-size:1.05rem;">
                The model prediction for <strong>{top_disease}</strong> is influenced by the combination of your selected symptoms: {symptom_str_list}.
            </p>
            <p style="color: #94a3b8; font-size: 0.9rem;">
                <em>Note: An individual symptom does not independently prove a disease; the prediction is derived from the co-occurrence pattern evaluated across decision trees in the Random Forest ensemble.</em>
            </p>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Expandable "How to Interpret This Result" Section
            with st.expander("❓ How to interpret this result"):
                st.markdown("""
                - **What the score means**: The **Model Prediction Score** (e.g., 80%) is a relative probability assigned by the Random Forest classifier based on symptom patterns present in its training dataset.
                - **What it does NOT mean**: It is **not** a clinical diagnostic certainty or a percentage chance of disease occurrence in a clinical setting.
                - **Distinction from Global Importance**: Global feature importance (shown in the Analytics tab) indicates which symptoms are overall most discriminative across all 42 diseases. Individual predictions depend specifically on the co-occurrence of your selected symptoms.
                - **Next steps**: Share these symptom details with a licensed healthcare professional for medical evaluation.
                """)

            # Precautionary Recommendations Card
            st.markdown("""
            <div class="glass-card">
                <h3 style="color: #38bdf8; margin-top: 0;">🛡️ Recommended Actionable Precautions</h3>
            """, unsafe_allow_html=True)

            for step in disease_meta.get("precautions", []):
                st.markdown(f'<div class="precaution-item">🔹 {step}</div>', unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 2: MODEL EXPLAINABILITY & BENCHMARKS
# ---------------------------------------------------------
with tab2:
    st.markdown("### 🧠 Random Forest Global Feature Importance")
    st.write("Global feature importances reflect how heavily the Random Forest model relies on each symptom across all 42 disease categories:")

    # Top 10 Most Important Symptoms
    all_imps = metrics_summary.get("all_feature_importances", metrics_summary.get("top_feature_importances", {}))
    
    if all_imps:
        # Sort feature importances descending
        sorted_imps = sorted(all_imps.items(), key=lambda x: x[1], reverse=True)
        top10_imps = sorted_imps[:10]

        st.markdown("#### 🌟 Top 10 Most Important Symptoms (Global)")
        top10_cols = st.columns(5)
        for idx, (sym, val) in enumerate(top10_imps[:5]):
            with top10_cols[idx]:
                st.markdown(f'<div class="metric-card"><h5 style="color:#94a3b8;margin:0;">#{idx+1} {sym.replace("_"," ").title()}</h5><h3 style="color:#38bdf8;margin:4px 0 0 0;">{val:.4f}</h3></div>', unsafe_allow_html=True)
        
        top10_cols2 = st.columns(5)
        for idx, (sym, val) in enumerate(top10_imps[5:10]):
            with top10_cols2[idx]:
                st.markdown(f'<div class="metric-card"><h5 style="color:#94a3b8;margin:0;">#{idx+6} {sym.replace("_"," ").title()}</h5><h3 style="color:#38bdf8;margin:4px 0 0 0;">{val:.4f}</h3></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Horizontal Feature Importance Visualization
        top15_df = pd.DataFrame({
            "Symptom": [s.replace("_", " ").title() for s, _ in sorted_imps[:15]],
            "Gini Importance": [v for _, v in sorted_imps[:15]]
        }).sort_values(by="Gini Importance", ascending=True)

        fig_imp = px.bar(
            top15_df,
            x="Gini Importance",
            y="Symptom",
            orientation="h",
            title="Global Feature Importance Ranking (Top 15 Symptoms)",
            color="Gini Importance",
            color_continuous_scale="Viridis"
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        # Searchable / Expandable Table for all 134 features
        with st.expander("🔍 View Complete Feature Importance Table (All 134 Symptoms)"):
            all_imp_df = pd.DataFrame({
                "Symptom Feature": [s.replace("_", " ").title() for s, _ in sorted_imps],
                "Raw Feature Name": [s for s, _ in sorted_imps],
                "Gini Importance Weight": [v for _, v in sorted_imps]
            })
            st.dataframe(all_imp_df, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 Audited Classifier Benchmarks")
    st.write("Performance evaluation across 5-Fold Stratified Cross-Validation and 80/20 Train-Test Split:")

    bench_df = pd.DataFrame(metrics_summary["benchmarks"]).T.reset_index()
    bench_df.rename(columns={"index": "Model Architecture"}, inplace=True)

    fig_bench = px.bar(
        bench_df,
        x="Model Architecture",
        y=["cv_accuracy_mean", "test_accuracy", "test_f1"],
        barmode="group",
        title="Audited Classifier Performance Comparison",
        labels={"value": "Performance Score", "variable": "Metric"},
        color_discrete_sequence=["#38bdf8", "#22c55e", "#a855f7"]
    )
    fig_bench.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0.5, 1.05])
    )
    st.plotly_chart(fig_bench, use_container_width=True)

    st.markdown("#### Audited Performance Matrix")
    st.dataframe(bench_df.style.highlight_max(axis=0, color="#1e3a8a"), use_container_width=True)

# ---------------------------------------------------------
# TAB 3: DISEASE KNOWLEDGE BASE CATALOG
# ---------------------------------------------------------
with tab3:
    st.markdown("### 📖 Clinical Disease Knowledge Base Catalog")
    st.write("Browse medical information, precautions, and specialist routing for all 42 supported target diagnoses:")

    search_term = st.text_input("🔍 Search Disease by Name:", "")

    filtered_diseases = {k: v for k, v in disease_info.items() if search_term.lower() in k.lower()}

    for d_name, d_data in filtered_diseases.items():
        sev = d_data.get("severity", "Moderate")
        with st.expander(f"🩺 **{d_name}** — Severity: {sev} | Specialist: {d_data.get('specialist')}"):
            st.write(f"**Description:** {d_data.get('description')}")
            st.write(f"**Recommended Specialist:** {d_data.get('specialist')}")
            st.write("**Precautions:**")
            for p in d_data.get("precautions", []):
                st.write(f"- {p}")

# ---------------------------------------------------------
# TAB 4: SAFETY & DISCLAIMERS
# ---------------------------------------------------------
with tab4:
    st.markdown("""
    <div class="glass-card">
        <h3 style="color: #ef4444; margin-top: 0;">⚕️ Safety & Medical Disclaimer</h3>
        <p>
            <strong>This system is designed solely as an artificial intelligence decision support demonstration and educational framework.</strong>
        </p>
        <ul>
            <li><strong>Not Medical Advice:</strong> Information generated by this application does not constitute formal medical diagnosis, treatment plan, or medical advice.</li>
            <li><strong>Emergency Situations:</strong> If you or someone you are evaluating is experiencing severe symptoms such as sudden chest pain, severe shortness of breath, loss of consciousness, or symptoms of stroke, call emergency services (911/112) immediately.</li>
            <li><strong>Physician Consultation:</strong> Always consult with a qualified medical healthcare provider regarding any health condition or medical concerns.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
