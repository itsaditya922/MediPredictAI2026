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
st.set_page_config(page_title="Diabetes | MediPredict AI", page_icon="🩸", layout="wide")
inject_global_css()
require_login()
render_navbar("Diabetes Prediction")

# Set paths to ML assets
MODEL_DIR = APP_DIR / "models" / "diabetes"

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_DIR / "model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    expected_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
    return model, scaler, expected_columns

try:
    model, scaler, expected_columns = load_assets()
except Exception as e:
    st.error(f"Error loading diabetes model files: {e}")
    st.stop()

# Replaces the crashing render_brand_logo with your reliable live doctor board component
common.render_live_doctor_panel()

st.markdown(
    """
    <div class="mp-card" style="margin-bottom:1rem;">
        <h2>🩸 Diabetes Risk Prediction Matrix</h2>
        <p style="color:#475569;">Provide the following health metrics to analyze the likelihood of diabetes risk via neural matching vectors.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("diabetes_form"):
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
        glucose = st.slider("Glucose Level (mg/dL)", 0, 200, 100)
        blood_pressure = st.slider("Blood Pressure (mm Hg)", 0, 150, 70)
        skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 20)

    with col2:
        insulin = st.slider("Insulin Level (μU/mL)", 0, 900, 30)
        bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.000, max_value=3.000, value=0.471, format="%.3f")
        age = st.slider("Age (Years)", 21, 100, 33)

    submitted = st.form_submit_button("Predict Diabetes Risk")

if submitted:
    raw_input = {
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness, "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": dpf, "Age": age,
        "BMI_Age": bmi * age, "Glucose_BMI": glucose * bmi,
    }
    raw_input["BMI_Category_Normal"] = 1 if 18.5 <= bmi < 25 else 0
    raw_input["BMI_Category_Overweight"] = 1 if 25 <= bmi < 30 else 0
    raw_input["BMI_Category_Obese"] = 1 if bmi >= 30 else 0
    raw_input["Age_Group_Middle"] = 1 if 31 <= age <= 50 else 0
    raw_input["Age_Group_Senior"] = 1 if 51 <= age <= 65 else 0
    raw_input["Age_Group_Elder"] = 1 if age > 65 else 0
    raw_input["Glucose_Category_Prediabetic"] = 1 if 140 <= glucose < 200 else 0
    raw_input["Glucose_Category_Diabetic"] = 1 if glucose >= 200 else 0

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        probabilities = model.predict_proba(scaled_input)[0]
        risk_percentage = probabilities[1] * 100

        st.divider()
        st.subheader("Analysis Outcome")
        if prediction == 1:
            st.error(f"⚠️ **High Risk Detected** (Likelihood: {risk_percentage:.1f}%)")
            st.markdown(
                "The model suggests a strong correlation with diabetic trends based on "
                "your inputs. Please consult a healthcare professional for clinical diagnostics."
            )
        else:
            st.success(f"✅ **Low Risk Detected** (Confidence: {probabilities[0]*100:.1f}%)")
            st.markdown("The metrics fall safely within a standard, lower-risk profile context.")

        c1, c2 = st.columns(2)
        c1.metric("🟢 Low Risk", f"{probabilities[0]*100:.2f}%")
        c2.metric("🔴 High Risk", f"{probabilities[1]*100:.2f}%")

        st.session_state.setdefault("medical_report_data", {})["diabetes"] = {
            "status": "High Risk" if prediction == 1 else "Low Risk",
            "probability": f"{risk_percentage:.1f}%",
            "summary": (
                "Diabetes risk is elevated based on the submitted clinical indicators."
                if prediction == 1 else "Diabetes risk appears low based on the submitted clinical indicators."
            ),
            "risk_level": "high" if prediction == 1 else "low",
        }

        st.markdown("### Professional Diagnostic Report Output")
        render_full_medical_report_download()
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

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