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

# Clean, safe import of your shared module configuration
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
st.set_page_config(page_title="Kidney Disease | MediPredict AI", page_icon="🫘", layout="wide")
inject_global_css()
require_login()
render_navbar("Kidney Disease (CKD) Prediction")

# Local Path Configurations (Bypassing the missing mp_common function)
MODEL_PATH = APP_DIR / "models" / "kidney" / "ckd_final_model.pkl"
META_PATH = APP_DIR / "models" / "kidney" / "model_metadata.json"

RISK_FEATURES = ["su", "pe", "ane"]
FIELD_LABELS = {
    "age": "Age (years)", "bp": "Blood pressure (mm/Hg)", "sg": "Specific gravity",
    "al": "Albumin", "sc": "Serum creatinine", "hemo": "Hemoglobin",
    "pcv": "Packed cell volume", "rc": "Red blood cell count", "htn": "Hypertension",
    "dm": "Diabetes mellitus", "bu": "Blood urea", "sod": "Sodium",
    "bgr": "Blood glucose random", "su": "Sugar present", "pe": "Pedal edema",
    "ane": "Anemia",
}

# Top Summary Banner Configuration
st.markdown(
    """
    <div class="mp-card" style="margin-bottom: 1rem;">
        <h2>🫘 Kidney Disease (CKD) Risk Prediction</h2>
        <p style="color:#475569;">A clinical screening tool for early chronic kidney disease risk, using lab values and clinical risk indicators.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Connect live doctor availability panel safely
if hasattr(common, "render_live_doctor_panel"):
    common.render_live_doctor_panel()

model_ready = MODEL_PATH.exists() and META_PATH.exists()

if not model_ready:
    st.markdown(
        """
        <div class="mp-card" style="border: 1px dashed #0f766e; background: #f0f9ff; margin-top: 1rem;">
            <span class="mp-badge mp-badge-pending">AWAITING MODEL FILES</span>
            <h3 style="margin-top:0.6rem; color:#0f766e;">Kidney Disease Module Pending</h3>
            <p style="color:#475569;">
                The Kidney Disease predictor is configured and ready. Add the required
                model files below to enable the prediction flow.
            </p>
            <ul style="color:#475569;">
                <li><code>models/kidney/ckd_final_model.pkl</code></li>
                <li><code>models/kidney/model_metadata.json</code></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()
    st.stop()


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta

model, meta = load_model_and_meta()
features = meta["feature_names"]

with st.form("kidney_form"):
    st.markdown("#### Patient Clinical Measurements")
    col1, col2, col3 = st.columns(3)
    inputs = {}
    for idx, feature in enumerate(features):
        if feature == "clinical_risk_flags" or feature in RISK_FEATURES:
            continue
        label = FIELD_LABELS.get(feature, feature.upper())
        widget = [col1, col2, col3][idx % 3]
        inputs[feature] = widget.number_input(label, value=0.0, format="%.2f", step=0.1)

    st.markdown("#### Clinical Risk Indicators")
    risk_cols = st.columns(3)
    for idx, feature in enumerate(RISK_FEATURES):
        if feature in features:
            choice = risk_cols[idx % 3].selectbox(FIELD_LABELS[feature], options=["No", "Yes"])
            inputs[feature] = 1 if choice == "Yes" else 0

    submitted = st.form_submit_button("Calculate CKD Risk")

if submitted:
    try:
        # Construct DataFrame inline matching the expected features layout
        input_df = pd.DataFrame([inputs])[features]
        
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        st.divider()
        if prediction == 1:
            st.error("⚠️ Potential CKD risk detected")
            risk_level = "high"
            summary = "Kidney disease risk is elevated based on the submitted clinical indicators."
        else:
            st.success("✅ Low CKD risk detected")
            risk_level = "low"
            summary = "Kidney disease risk appears low based on the submitted clinical indicators."
            
        st.metric("Estimated CKD probability", f"{probability:.2%}")

        st.session_state.setdefault("medical_report_data", {})["kidney"] = {
            "status": "High Risk" if prediction == 1 else "Low Risk",
            "probability": f"{probability*100:.1f}%",
            "summary": summary,
            "risk_level": risk_level,
        }

        st.markdown("### Professional Diagnostic Report Output")
        render_full_medical_report_download()
    except Exception as e:
        st.error(f"An error occurred during prediction validation: {e}")

st.markdown(
    """
    <div class="mp-disclaimer">
        ⚠️ This estimate is generated by an automated machine learning matrix and is not a medical
        diagnosis. Consult Dr. Aditya Kushwaha or a licensed healthcare provider for formal clinical actions.
    </div>
    """,
    unsafe_allow_html=True,
)
render_footer()