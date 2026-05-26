import streamlit as st
import numpy as np
import joblib
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor | KNN",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #c0392b 0%, #e74c3c 50%, #e91e63 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(231,76,60,0.25);
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; font-weight: 700; }
    .main-header p  { color: rgba(255,255,255,0.85); margin: 0.4rem 0 0; font-size: 1rem; }

    .result-positive {
        background: linear-gradient(135deg, #ffeaa7, #fdcb6e);
        border-left: 5px solid #e17055;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .result-negative {
        background: linear-gradient(135deg, #d5f4e6, #a8e6cf);
        border-left: 5px solid #00b894;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .result-positive h3, .result-negative h3 { margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-positive p, .result-negative p   { margin: 0; font-size: 0.95rem; color: #555; }

    .metric-card {
        background: white;
        border: 1px solid #f0f0f0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #e74c3c; }
    .metric-card .label { font-size: 0.8rem; color: #888; margin-top: 0.2rem; }

    .stButton > button {
        background: linear-gradient(135deg, #c0392b, #e74c3c) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2.5rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.2s !important;
        box-shadow: 0 4px 15px rgba(231,76,60,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(231,76,60,0.45) !important;
    }

    .sidebar-info {
        background: #fff5f5;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #ffd5d5;
    }
    .sidebar-info p { margin: 0; font-size: 0.85rem; color: #666; }

    div[data-testid="metric-container"] {
        background: white;
        border: 1px solid #f0f0f0;
        border-radius: 10px;
        padding: 0.8rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model  = joblib.load(os.path.join(BASE_DIR, "models", "knn_model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load model: {e}")

# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>❤️ Heart Disease Predictor</h1>
    <p>K-Nearest Neighbours Classifier · Enter patient vitals to assess heart disease risk</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📋 Patient Information")
    st.markdown('<div class="sidebar-info"><p>Fill in all fields accurately for the best prediction results.</p></div>', unsafe_allow_html=True)

    st.markdown("### 🧬 Demographics")
    age = st.slider("Age (years)", 20, 80, 50)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

    st.markdown("### 🫀 Cardiac Symptoms")
    cp = st.selectbox(
        "Chest Pain Type",
        options=[0, 1, 2, 3],
        format_func=lambda x: {0:"Typical Angina", 1:"Atypical Angina",
                                2:"Non-Anginal Pain", 3:"Asymptomatic"}[x]
    )
    thalach = st.slider("Max Heart Rate Achieved (bpm)", 60, 220, 150)
    exang   = st.selectbox("Exercise-Induced Angina", options=[0,1], format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    slope   = st.selectbox("Slope of ST Segment", options=[0,1,2], format_func=lambda x: {0:"Upsloping", 1:"Flat", 2:"Downsloping"}[x])

    st.markdown("### 🩸 Lab Results")
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 120)
    chol     = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0,1], format_func=lambda x: "No" if x == 0 else "Yes")
    restecg  = st.selectbox("Resting ECG", options=[0,1,2],
                             format_func=lambda x: {0:"Normal", 1:"ST-T Abnormality", 2:"LV Hypertrophy"}[x])

    st.markdown("### 🔬 Other Tests")
    ca   = st.selectbox("Major Vessels Colored by Fluoroscopy", options=[0,1,2,3])
    thal = st.selectbox("Thalassemia", options=[1,2,3],
                         format_func=lambda x: {1:"Normal", 2:"Fixed Defect", 3:"Reversible Defect"}[x])

# ── Main Panel ──────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f'<div class="metric-card"><div class="value">{age}</div><div class="label">Age</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div class="value">{thalach}</div><div class="label">Max Heart Rate</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><div class="value">{chol}</div><div class="label">Cholesterol</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Summary ─────────────────────────────────────────────────────────────────────
with st.expander("📊 Full Input Summary", expanded=False):
    import pandas as pd
    feature_names = ['age','sex','cp','trestbps','chol','fbs','restecg',
                     'thalach','exang','oldpeak','slope','ca','thal']
    input_vals = [age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]
    summary_df = pd.DataFrame({'Feature': feature_names, 'Value': input_vals})
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ── Predict ──────────────────────────────────────────────────────────────────────
st.markdown("### 🔮 Prediction")
predict_btn = st.button("Analyse Risk →")

if predict_btn:
    if not model_loaded:
        st.error("Model not loaded. Please check the models/ folder.")
    else:
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                 thalach, exang, oldpeak, slope, ca, thal]])
        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0]

        prob_positive = probability[1] * 100
        prob_negative = probability[0] * 100

        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <h3>⚠️ High Risk of Heart Disease Detected</h3>
                <p>The model predicts <strong>presence of heart disease</strong> with
                <strong>{prob_positive:.1f}% confidence</strong>. Please consult a cardiologist promptly.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <h3>✅ Low Risk — No Heart Disease Detected</h3>
                <p>The model predicts <strong>absence of heart disease</strong> with
                <strong>{prob_negative:.1f}% confidence</strong>. Continue healthy lifestyle habits.</p>
            </div>
            """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("No Disease Probability", f"{prob_negative:.1f}%")
        c2.metric("Heart Disease Probability", f"{prob_positive:.1f}%")

        st.progress(int(prob_positive))

        st.info("⚠️ **Disclaimer**: This tool is for educational purposes only and does not replace professional medical diagnosis.")

# ── Footer ───────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#aaa; font-size:0.8rem;'>"
    "Built with Streamlit · KNN Classifier · Heart Disease Dataset"
    "</p>",
    unsafe_allow_html=True
)
