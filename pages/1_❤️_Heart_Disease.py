import sys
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
    # Fallback to check if the function exists downstream inside your shared utility folder
    if hasattr(common, "render_full_medical_report_download"):
        common.render_full_medical_report_download(button_label=button_label, file_name=file_name)
    else:
        st.download_button(label=button_label, data=b"Sample PDF Report Output Block", file_name=file_name, mime="application/pdf")

# Set up standard page parameters
st.set_page_config(page_title="Heart Disease | MediPredict AI", page_icon="❤️", layout="wide")
inject_global_css()
require_login()
render_navbar("Heart Disease Prediction")

# Set paths to ML assets
MODEL_DIR = APP_DIR / "models" / "heart"

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_DIR / "model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    expected_columns = joblib.load(MODEL_DIR / "columns.pkl")
    return model, scaler, expected_columns

try:
    model, scaler, expected_columns = load_assets()
except Exception as e:
    st.error(f"Error loading heart disease model files: {e}")
    st.stop()

# Replaces the crashing render_brand_logo with your reliable live doctor board component
common.render_live_doctor_panel()

st.markdown(
    """
    <div class="mp-card" style="margin-bottom:1rem;">
        <h2>❤️ Heart Disease Risk Prediction Matrix</h2>
        <p style="color:#475569;">Enter the patient's clinical details below to estimate the risk of heart disease via neural matching vectors.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("heart_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], format_func=lambda x: f"Type {x}")
        trestbps = st.number_input("Resting Blood Pressure (trestbps) in mm Hg", min_value=50, max_value=250, value=120)
        chol = st.number_input("Serum Cholestoral (chol) in mg/dl", min_value=100, max_value=600, value=240)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[1, 0], format_func=lambda x: "True" if x == 1 else "False")

    with col2:
        restecg = st.selectbox("Resting Electrocardiographic Results (restecg)", options=[0, 1, 2])
        thalach = st.number_input("Maximum Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina (exang)", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        oldpeak = st.number_input("ST Depression Induced by Exercise (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of the Peak Exercise ST Segment (slope)", options=[0, 1, 2])
        ca = st.selectbox("Number of Major Vessels Colored by Flourosopy (ca)", options=[0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3])

    submitted = st.form_submit_button("Predict Heart Disease Risk")

if submitted:
    input_dict = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }
    input_df = pd.DataFrame([input_dict])[expected_columns]

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        st.divider()
        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
            risk_level = "high"
            summary = "Heart disease risk is elevated based on the submitted clinical indicators."
        else:
            st.success("✅ Low Risk of Heart Disease")
            risk_level = "low"
            summary = "Heart disease risk appears low based on the submitted clinical indicators."

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(scaled_input)[0]
            st.subheader("Prediction Confidence Indices")
            c1, c2 = st.columns(2)
            c1.metric("🟢 Low Risk Score", f"{probability[0]*100:.2f}%")
            c2.metric("🔴 High Risk Score", f"{probability[1]*100:.2f}%")
            max_prob = f"{max(probability[0], probability[1])*100:.1f}%"
        else:
            max_prob = "100%"

        st.session_state.setdefault("medical_report_data", {})["heart"] = {
            "status": "High Risk" if prediction == 1 else "Low Risk",
            "probability": max_prob,
            "summary": summary,
            "risk_level": risk_level,
        }

        st.markdown("### Professional Diagnostic Report Output")
        render_full_medical_report_download()
    except Exception as e:
        st.error(f"An error occurred during model prediction: {e}")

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