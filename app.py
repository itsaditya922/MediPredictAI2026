from pathlib import Path

import streamlit as st

from common import (
    inject_global_css, render_navbar, render_footer, render_brand_logo,
    render_live_doctor_panel, do_login, do_logout,
    BRAND_NAME, BRAND_TAGLINE, DEMO_USERS,
    MODEL_ACCURACIES, get_logo_base64,
)

st.set_page_config(
    page_title=f"{BRAND_NAME} | Home",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""

# ============================================================
# LOGIN SCREEN
# ============================================================
if not st.session_state["logged_in"]:
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown(
            """
            <div style="text-align:center; margin-bottom:0.8rem;">
                <div style="display:flex; justify-content:center; align-items:center; gap:0.5rem; margin-bottom:0.2rem;">
                    <span style="font-size:2rem; font-weight:900; color:#0c4a6e; letter-spacing:-0.03em;">MediPredict AI</span>
                </div>
                <div style="color:#64748b; font-weight:700; font-size:0.9rem;">Multi-disease AI risk screening platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mp-card">', unsafe_allow_html=True)
        tab_login, tab_about = st.tabs(["Login", "About"])

        with tab_login:
            st.markdown("#### Sign in to continue")
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            c1, c2 = st.columns([1, 1])
            with c1:
                login_clicked = st.button("Login", width="stretch")
            with c2:
                st.caption("Demo credentials")

            if login_clicked:
                if do_login(username, password):
                    st.success(f"Welcome back, {username}! Redirecting...")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

            with st.expander("Demo accounts (for testing)"):
                for u, p in DEMO_USERS.items():
                    st.code(f"username: {u}   |   password: {p}", language=None)
                st.caption(
                    "This is a demo login for showcasing the app. Swap it out for a real "
                    "authentication backend before deploying to real patients/users."
                )

        with tab_about:
            st.markdown(
                """
### MediPredict AI

**MediPredict AI** combines four AI-powered disease prediction models.

#### Supported Modules

- Heart Disease
- Diabetes
- Kidney Disease (CKD)
- Liver Disease

This application is intended for educational and screening purposes only.
It is not a substitute for professional medical diagnosis.
                """
            )

    st.markdown("</div>", unsafe_allow_html=True)
    render_footer()
    st.stop()


# ============================================================
# LOGGED-IN DASHBOARD — Professional Redesign
# ============================================================
render_navbar("Dashboard")

# -- Welcome bar --
user_name = st.session_state.get("username", "User")

st.markdown(
    f"""
    <div class="mp-welcome">
        <div class="mp-welcome-left">
            <h1>Welcome back, {user_name.title()}</h1>
            <p>Access all clinical screening modules from one dashboard.</p>
        </div>
        <div class="mp-welcome-right">
            <div class="mp-user-badge"> Clinician Portal</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
render_live_doctor_panel()

# -- Prediction modules section header --
st.markdown(
    """
    <div class="mp-section-header">
        <h2> Clinical Screening Modules</h2>
        <hr style="flex:1;height:3px;background:#1e293b;border:none;border-radius:2px;" />
    </div>
    """,
    unsafe_allow_html=True,
)

# -- Check kidney model readiness --
kidney_model_ready = (
    (Path(__file__).resolve().parent / "models" / "kidney" / "ckd_final_model.pkl").exists()
    or (Path(__file__).resolve().parent / "ckd_final_model.pkl").exists()
)

# -- Pre-encode all disease logos --
logo_files = {
    "heart":    "heart logo.png",
    "diabetes": "diabetes logo.png",
    "kidney":   "kidney logo.png",
    "liver":    "liver logo.png",
}
logo_data: dict[str, str | None] = {}
for key, fname in logo_files.items():
    logo_data[key] = get_logo_base64(fname)

# -- Module data --
modules = [
    {
        "key": "heart",
        "title": "Heart Disease",
        "desc": "Estimate heart disease risk from clinical & ECG indicators including age, cholesterol, and thalach.",
        "page": "pages/1_Heart_Disease.py",
        "status": "ready",
    },
    {
        "key": "diabetes",
        "title": "Diabetes",
        "desc": "Estimate diabetes risk from glucose, BMI, insulin, and pedigree function metrics.",
        "page": "pages/2_Diabetes.py",
        "status": "ready",
    },
    {
        "key": "kidney",
        "title": "Kidney Disease (CKD)",
        "desc": "Estimate chronic kidney disease risk from lab values — hemoglobin, creatinine, sugar, and more.",
        "page": "pages/3_Kidney_Disease.py",
        "status": "ready" if kidney_model_ready else "pending",
    },
    {
        "key": "liver",
        "title": "Liver Disease",
        "desc": "Estimate liver disease risk from bilirubin, enzyme levels, and protein markers.",
        "page": "pages/4_Liver_Disease.py",
        "status": "ready",
    },
]

# -- Launch buttons row --
cols = st.columns(4)
for col, m in zip(cols, modules):
    with col:
        if st.button(f"Launch {m['title']}", key=f"btn_{m['title']}", use_container_width=True):
            st.switch_page(m["page"])

# -- Disclaimer --
st.markdown(
    """
    <div class="mp-disclaimer">
        <strong>Medical disclaimer:</strong> MediPredict AI provides
        AI-generated risk estimates for educational and screening-support
        purposes only. It is not a diagnostic tool and does not replace
        professional medical advice. Always consult a licensed healthcare
        provider for clinical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer()