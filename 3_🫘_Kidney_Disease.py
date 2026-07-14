import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from common import (
    inject_global_css, render_navbar, render_footer, require_login,
    render_full_medical_report_download, BRAND_NAME,
    resolve_kidney_model_artifacts, prepare_kidney_feature_frame,
)

st.set_page_config(page_title=f"{BRAND_NAME} | Kidney Disease", page_icon="🫘", layout="wide")
inject_global_css()
require_login()
render_navbar("Kidney Disease (CKD)")

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH, META_PATH = resolve_kidney_model_artifacts(MODEL_DIR)

# Kidney module gets its own accent color (teal/blue elsewhere -> amber/brown here)
KIDNEY_ACCENT = "#b45309"
st.markdown(
    f"""
    <style>
        .kd-card {{ background:#fff; border-radius:1.1rem; padding:1.3rem 1.5rem;
            box-shadow:0 14px 32px rgba(15,23,42,0.07); border:1px solid #f3e0c7; }}
        .kd-header {{ color:{KIDNEY_ACCENT} !important; }}
        .stButton>button {{
            background: linear-gradient(135deg, {KIDNEY_ACCENT} 0%, #92400e 100%) !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(f"### 🫘 <span class='kd-header'>Kidney Disease (CKD) Risk Prediction</span>", unsafe_allow_html=True)
st.write(
    "Enter the lab values below. All fields use standard clinical units. "
    "This tool provides an AI-generated risk estimate — it is not a diagnosis."
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    meta = {}
    if META_PATH.exists():
        with open(META_PATH) as f:
            meta = json.load(f)
    return model, meta


model, meta = load_model()

if model is None:
    st.warning(
        "⚠️ Model files not found in `models/kidney/`. Add `ckd_final_model.pkl` "
        "and `model_metadata.json`, then reload this page."
    )
    render_footer()
    st.stop()

feature_names = meta.get("feature_names", [
    "hemo", "pcv", "sc", "sg", "rc", "al", "htn", "dm",
    "bu", "sod", "bgr", "age", "bp", "clinical_risk_flags",
])
target_mapping = meta.get("target_mapping", {"0": "notckd", "1": "ckd"})

st.markdown('<div class="kd-card">', unsafe_allow_html=True)
with st.form("kidney_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", 1, 110, 45)
        bp = st.number_input("Blood Pressure (mm/Hg)", 40, 200, 80)
        sg = st.number_input("Specific Gravity (urine)", 1.000, 1.030, 1.020, step=0.001, format="%.3f")
        al = st.slider("Albumin (0-5 scale)", 0, 5, 0)
        sod = st.number_input("Sodium (mEq/L)", 100, 160, 138)
    with c2:
        bgr = st.number_input("Blood Glucose Random (mg/dl)", 50, 500, 100)
        bu = st.number_input("Blood Urea (mg/dl)", 5, 300, 30)
        sc = st.number_input("Serum Creatinine (mg/dl)", 0.1, 20.0, 1.0, step=0.1)
        hemo = st.number_input("Hemoglobin (g/dl)", 3.0, 18.0, 14.0, step=0.1)
        pcv = st.number_input("Packed Cell Volume (%)", 10, 55, 40)
    with c3:
        rc = st.number_input("Red Blood Cell Count (millions/cmm)", 2.0, 7.0, 5.0, step=0.1)
        htn = st.selectbox("Hypertension", ["No", "Yes"])
        dm = st.selectbox("Diabetes Mellitus", ["No", "Yes"])

    submitted = st.form_submit_button("🔍 Predict Kidney Disease Risk", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

if submitted:
    htn_val = 1 if htn == "Yes" else 0
    dm_val = 1 if dm == "Yes" else 0

    # NOTE: "clinical_risk_flags" is an engineered composite feature used during
    # training (see model_metadata.json). The original feature-engineering script
    # (kidney_pipeline_reference/02_feature_selection.py) was not included with
    # the uploaded files, so this is a reasonable clinical reconstruction: a count
    # of abnormal indicators. If your original pipeline computed this differently,
    # swap the formula below to match it exactly, or the risk score may be off.
    clinical_risk_flags = sum([
        htn_val == 1,
        dm_val == 1,
        al >= 1,
        sc > 1.2,
        bu > 40,
        bgr > 140,
    ])

    row = {
        "hemo": hemo, "pcv": pcv, "sc": sc, "sg": sg, "rc": rc, "al": al,
        "htn": htn_val, "dm": dm_val, "bu": bu, "sod": sod, "bgr": bgr,
        "age": age, "bp": bp, "clinical_risk_flags": clinical_risk_flags,
    }
    X = prepare_kidney_feature_frame(row, feature_names)

    proba = model.predict_proba(X)[0]
    pred_class = model.predict(X)[0]
    ckd_index = list(model.classes_).index(1) if 1 in list(model.classes_) else int(pred_class)
    ckd_prob = float(proba[ckd_index]) * 100

    is_high_risk = target_mapping.get(str(pred_class), str(pred_class)) == "ckd"

    st.markdown("---")
    r1, r2 = st.columns([1, 2])
    with r1:
        if is_high_risk:
            st.error(f"### ⚠️ High Risk\n**{ckd_prob:.1f}%** predicted probability of CKD")
        else:
            st.success(f"### ✅ Low Risk\n**{ckd_prob:.1f}%** predicted probability of CKD")
    with r2:
        st.progress(min(max(ckd_prob / 100, 0.0), 1.0))
        st.caption(
            "This is a statistical estimate based on the values entered, not a clinical diagnosis. "
            "Please consult a nephrologist or your physician for confirmation and next steps."
        )

    st.session_state.setdefault("medical_report_data", {})
    st.session_state["medical_report_data"]["kidney"] = {
        "status": "High Risk" if is_high_risk else "Low Risk",
        "probability": f"{ckd_prob:.1f}%",
        "risk_level": "high" if is_high_risk else "low",
        "summary": "Elevated CKD risk indicators present." if is_high_risk
                   else "No elevated CKD risk indicators detected.",
    }

    with st.expander("📥 Download combined report"):
        render_full_medical_report_download()
render_footer()
