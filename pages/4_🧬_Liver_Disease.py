import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# Connect to the parent directory where mp_common sits
APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Clean, safe import of your modified shared module configuration
import mp_common as common

# Map core dashboard functionalities
inject_global_css = common.inject_global_css
render_navbar = common.render_navbar
render_footer = common.render_footer
require_login = common.require_login

def render_full_medical_report_download(button_label="📄 Download Medicare AI Report (PDF)", file_name="medicare_ai_report.pdf"):
    if hasattr(common, "render_full_medical_report_download"):
        common.render_full_medical_report_download(button_label=button_label, file_name=file_name)
    else:
        st.download_button(label=button_label, data=b"Sample PDF Report Output Block", file_name=file_name, mime="application/pdf")

# Set up standard page parameters
st.set_page_config(page_title="Liver Disease | MediPredict AI", page_icon="🧬", layout="wide")
inject_global_css()
require_login()
render_navbar("Liver Disease Prediction")

# ML Asset Path Configurations
MODEL_PATH = APP_DIR / "models" / "liver" / "model.pkl"
SCALER_PATH = APP_DIR / "models" / "liver" / "scaler.pkl"
META_PATH = APP_DIR / "models" / "liver" / "meta.pkl"

LABELS = {
    "age": "Age (years)",
    "gender": "Gender",
    "tot_bilirubin": "Total Bilirubin (mg/dL)",
    "direct_bilirubin": "Direct Bilirubin (mg/dL)",
    "tot_proteins": "Total Proteins (g/dL)",
    "albumin": "Albumin (g/dL)",
    "ag_ratio": "Albumin/Globulin Ratio",
    "sgpt": "SGPT / ALT (IU/L)",
    "sgot": "SGOT / AST (IU/L)",
    "alkphos": "Alkaline Phosphotase (IU/L)",
}
DEFAULTS = {
    "age": 45, "tot_bilirubin": 1.0, "direct_bilirubin": 0.3, "tot_proteins": 6.5,
    "albumin": 3.2, "ag_ratio": 0.9, "sgpt": 30.0, "sgot": 35.0, "alkphos": 200.0,
}

# Top Summary Banner Configuration
st.markdown(
    """
    <div class="mp-card" style="margin-bottom: 1rem;">
        <h2>🧬 Liver Disease Risk Prediction</h2>
        <p style="color:#475569;">Estimate liver disease risk from bilirubin, liver
        enzyme levels (SGPT/SGOT), protein markers, and the albumin/globulin ratio —
        trained on the Indian Liver Patient Dataset (ILPD).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Connect live doctor availability panel
if hasattr(common, "render_live_doctor_panel"):
    common.render_live_doctor_panel()

model_ready = MODEL_PATH.exists() and SCALER_PATH.exists() and META_PATH.exists()

if not model_ready:
    st.markdown(
        """
        <div class="mp-card" style="border: 1px dashed #f59e0b; background: #fffbeb; margin-top: 1rem;">
            <span class="mp-badge mp-badge-pending">AWAITING MODEL FILES</span>
            <h3 style="margin-top:0.6rem; color:#b45309;">This module is not connected yet</h3>
            <p style="color:#475569;">
                Drop <code>model.pkl</code>, <code>scaler.pkl</code>,
                and <code>meta.pkl</code> into <code>models/liver/</code> to activate it.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()
    st.stop()


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    meta = joblib.load(META_PATH)
    return model, scaler, meta

model, scaler, meta = load_assets()
features = meta["features"]
gender_classes = meta.get("gender_classes", ["Female", "Male"])
model_accuracy = meta.get("accuracy")

info_l, info_r = st.columns([3, 1])
with info_r:
    if model_accuracy:
        st.metric("Model test accuracy", f"{model_accuracy*100:.1f}%")

with st.form("liver_form"):
    st.markdown("#### Patient Details & Liver Function Test Values")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input(LABELS["age"], min_value=1, max_value=100, value=DEFAULTS["age"])
        gender = st.selectbox(LABELS["gender"], options=gender_classes)
        tot_bilirubin = st.number_input(LABELS["tot_bilirubin"], min_value=0.0, max_value=75.0, value=DEFAULTS["tot_bilirubin"], step=0.1)
        direct_bilirubin = st.number_input(LABELS["direct_bilirubin"], min_value=0.0, max_value=20.0, value=DEFAULTS["direct_bilirubin"], step=0.1)
        tot_proteins = st.number_input(LABELS["tot_proteins"], min_value=1.0, max_value=10.0, value=DEFAULTS["tot_proteins"], step=0.1)

    with col2:
        albumin = st.number_input(LABELS["albumin"], min_value=0.5, max_value=6.0, value=DEFAULTS["albumin"], step=0.1)
        ag_ratio = st.number_input(LABELS["ag_ratio"], min_value=0.1, max_value=3.0, value=DEFAULTS["ag_ratio"], step=0.1)
        sgpt = st.number_input(LABELS["sgpt"], min_value=1.0, max_value=2000.0, value=DEFAULTS["sgpt"], step=1.0)
        sgot = st.number_input(LABELS["sgot"], min_value=1.0, max_value=5000.0, value=DEFAULTS["sgot"], step=1.0)
        alkphos = st.number_input(LABELS["alkphos"], min_value=60.0, max_value=2200.0, value=DEFAULTS["alkphos"], step=1.0)

    submitted = st.form_submit_button("Predict Liver Disease Risk")

if submitted:
    row = {
        "age": age,
        "gender": gender_classes.index(gender),
        "tot_bilirubin": tot_bilirubin,
        "direct_bilirubin": direct_bilirubin,
        "tot_proteins": tot_proteins,
        "albumin": albumin,
        "ag_ratio": ag_ratio,
        "sgpt": sgpt,
        "sgot": sgot,
        "alkphos": alkphos,
    }
    input_df = pd.DataFrame([row])[features]

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0]
        risk_score = probability[1] * 100

        st.divider()
        st.subheader("Analysis Outcome")
        if prediction == 1:
            st.error(f"⚠️ **Elevated Liver Disease Risk** (Likelihood: {risk_score:.1f}%)")
            st.markdown(
                "The model detects patterns associated with liver dysfunction in these "
                "lab values. Please consult a healthcare professional for further evaluation."
            )
        else:
            st.success(f"✅ **Low Liver Disease Risk** (Confidence: {probability[0]*100:.1f}%)")
            st.markdown("These lab values fall within a lower-risk profile.")

        c1, c2 = st.columns(2)
        c1.metric("🟢 Low Risk", f"{probability[0]*100:.2f}%")
        c2.metric("🔴 Elevated Risk", f"{probability[1]*100:.2f}%")

        st.session_state.setdefault("medical_report_data", {})["liver"] = {
            "status": "Elevated Risk" if prediction == 1 else "Low Risk",
            "probability": f"{risk_score:.1f}%",
            "summary": (
                "Liver disease risk is elevated based on the submitted clinical indicators."
                if prediction == 1 else "Liver disease risk appears low based on the submitted clinical indicators."
            ),
            "risk_level": "high" if prediction == 1 else "low",
        }

        st.markdown("### Professional Diagnostic Report Output")
        render_full_medical_report_download()
    except Exception as e:
        st.error(f"An error occurred during prediction validation: {e}")

st.markdown(
    """
    <div class="mp-disclaimer">
        ⚠️ This estimate is generated by a machine learning model trained on the Indian
        Liver Patient Dataset (ILPD) and is not a medical diagnosis. Consult a licensed
        healthcare provider for clinical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
render_footer()