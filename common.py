"""
common.py
Shared config, styling and authentication helpers for MediPredict AI.
Import this at the top of app.py and every page in pages/.
"""
import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# ----------------------------------------------------------------------
# Demo user store.
# This is a simple in-memory/demo login so the site "feels" like a real
# product with access control. It is NOT secure and is not meant for
# production use — swap DEMO_USERS for a real database / auth provider
# (e.g. Supabase, Firebase Auth, streamlit-authenticator + hashed
# passwords) before deploying this publicly.
# ----------------------------------------------------------------------
DEMO_USERS = {
    "admin": "admin123",
    "doctor": "doctor123",
    "patient": "patient123",
}

BRAND_NAME = "MediPredict AI"
BRAND_TAGLINE = "Multi-disease AI risk screening, in one place."

PRIMARY = "#0c4a6e"      # deep clinical blue
ACCENT = "#0ea5a4"        # teal accent

# ── Model accuracy data (hardcoded from training runs) ─────────────────
# These are displayed as badges on the homepage module cards.
MODEL_ACCURACIES: dict[str, dict] = {
    "heart":   {"accuracy": 0.985, "label": "98.5%",  "model": "Random Forest"},
    "diabetes":{"accuracy": 0.822, "label": "82.2%",  "model": "Random Forest"},
    "kidney":  {"accuracy": 1.000, "label": "100%",   "model": "Random Forest"},
    "liver":   {"accuracy": 0.744, "label": "74.4%",  "model": "Random Forest"},
}


def inject_global_css():
    st.markdown(
        f"""
        <style>
            /* ── CSS Reset / Base ── */
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }}
            .stApp {{
                background: #f4f7fc;
                color: #0f172a;
                font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
            }}
            #MainMenu, footer {{visibility: hidden;}}

            h1, h2, h3, h4, h5, h6 {{
                font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
                font-weight: 800;
                color: {PRIMARY} !important;
                letter-spacing: -0.02em;
            }}
            h1 {{ font-size: 2rem; }}
            h2 {{ font-size: 1.35rem; }}
            h3 {{ font-size: 1.1rem; }}
            p, li, span, label {{ font-family: 'Inter', sans-serif; }}

            /* ── Brutalist card ── */
            .br-card {{
                background: white;
                border: 3px solid #1e293b;
                border-radius: 1rem;
                padding: 1.4rem 1.5rem;
                box-shadow: 6px 6px 0 #1e293b;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }}
            .br-card:hover {{
                transform: translate(-2px, -2px);
                box-shadow: 8px 8px 0 #1e293b;
            }}

            /* ── Button (brutalist) ── */
            .stButton>button {{
                background: {PRIMARY} !important;
                color: white !important;
                border: 3px solid #1e293b !important;
                border-radius: 0.7rem !important;
                padding: 0.6rem 1.2rem !important;
                font-weight: 800 !important;
                font-size: 0.9rem !important;
                box-shadow: 4px 4px 0 #1e293b !important;
                transition: transform 0.1s, box-shadow 0.1s !important;
                letter-spacing: 0.02em;
            }}
            .stButton>button:hover {{
                transform: translate(-2px, -2px) !important;
                box-shadow: 6px 6px 0 #1e293b !important;
                background: #0f5a8a !important;
            }}
            .stButton>button:active {{
                transform: translate(2px, 2px) !important;
                box-shadow: 1px 1px 0 #1e293b !important;
            }}

            /* ── Navbar ── */
            .mp-navbar {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                flex-wrap: wrap;
                background: white;
                border: 3px solid #1e293b;
                border-radius: 1rem;
                padding: 0.7rem 1.2rem;
                box-shadow: 5px 5px 0 #1e293b;
                margin-bottom: 1.5rem;
            }}
            .mp-navbar-left {{
                display: flex;
                align-items: center;
                gap: 0.8rem;
            }}
            .mp-logo-wrap {{
                display: flex;
                align-items: center;
                justify-content: center;
            }}
            .mp-logo-wrap img {{
                height: 34px;
                width: auto;
                object-fit: contain;
                display: block;
            }}
            .mp-navbar-title {{
                color: {PRIMARY} !important;
                font-size: 1rem;
                font-weight: 900;
                margin: 0;
                line-height: 1.2;
            }}
            .mp-navbar-sub {{
                color: #64748b !important;
                font-size: 0.7rem;
                font-weight: 600;
                margin: 0;
            }}
            .mp-nav-links {{
                display: flex;
                align-items: center;
                gap: 0.3rem;
                flex-wrap: wrap;
            }}
            .mp-nav-links a {{
                color: #334155;
                text-decoration: none;
                font-size: 0.82rem;
                font-weight: 700;
                padding: 0.4rem 0.7rem;
                border-radius: 0.5rem;
                border: 2px solid transparent;
                transition: all 0.12s ease;
            }}
            .mp-nav-links a:hover {{
                border-color: {ACCENT};
                background: #f0fdfa;
                color: {PRIMARY};
            }}
            .mp-nav-btn {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                text-decoration: none;
                color: white !important;
                font-weight: 800;
                padding: 0.5rem 1rem;
                border-radius: 0.7rem;
                background: {ACCENT};
                border: 3px solid #1e293b;
                box-shadow: 3px 3px 0 #1e293b;
                font-size: 0.82rem;
                transition: transform 0.1s, box-shadow 0.1s;
            }}
            .mp-nav-btn:hover {{
                transform: translate(-2px, -2px);
                box-shadow: 5px 5px 0 #1e293b;
            }}

            /* ── Login card ── */
            .mp-card {{
                background: white;
                border: 3px solid #1e293b;
                border-radius: 1rem;
                padding: 1.3rem 1.4rem;
                box-shadow: 6px 6px 0 #1e293b;
            }}

            /* ── Badges ── */
            .mp-badge {{
                display: inline-flex;
                align-items: center;
                gap: 0.3rem;
                padding: 0.25rem 0.6rem;
                border-radius: 999px;
                font-size: 0.68rem;
                font-weight: 800;
                letter-spacing: 0.03em;
                border: 2px solid #1e293b;
            }}
            .mp-badge-ready {{
                background: #dcfce7;
                color: #166534;
            }}
            .mp-badge-pending {{
                background: #fef3c7;
                color: #92400e;
            }}
            .mp-badge-accuracy {{
                background: #dbeafe;
                color: #1e40af;
            }}

            /* ── Welcome hero ── */
            .mp-welcome {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 2rem;
                background: white;
                border: 3px solid #1e293b;
                border-radius: 1rem;
                padding: 1.5rem 1.8rem;
                box-shadow: 5px 5px 0 #1e293b;
                margin-bottom: 1rem;
            }}
            .mp-welcome-left h1 {{
                margin: 0 0 0.15rem;
                font-size: 1.5rem;
            }}
            .mp-welcome-left p {{
                margin: 0;
                color: #64748b;
                font-size: 0.9rem;
                font-weight: 500;
            }}
            .mp-welcome-right {{
                display: flex;
                align-items: center;
                gap: 0.8rem;
            }}
            .mp-user-badge {{
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                background: #ccfbf1;
                color: #0f766e;
                padding: 0.4rem 0.8rem;
                border-radius: 0.6rem;
                font-size: 0.78rem;
                font-weight: 800;
                border: 2px solid #1e293b;
            }}

            /* ── Stats row ── */
            .mp-stats-row {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 1rem;
                margin: 1rem 0;
            }}
            .mp-stat-card {{
                background: white;
                border: 3px solid #1e293b;
                border-radius: 0.9rem;
                padding: 1rem 0.8rem;
                box-shadow: 4px 4px 0 #1e293b;
                text-align: center;
            }}
            .mp-stat-icon {{
                font-size: 1.6rem;
                margin-bottom: 0.25rem;
                display: block;
            }}
            .mp-stat-value {{
                font-size: 1.6rem;
                font-weight: 900;
                color: {PRIMARY};
                line-height: 1.1;
                margin-bottom: 0.1rem;
            }}
            .mp-stat-label {{
                font-size: 0.7rem;
                font-weight: 700;
                color: #64748b;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}

            /* ── Section header ── */
            .mp-section-header {{
                margin: 1.8rem 0 0.8rem;
                display: flex;
                align-items: center;
                gap: 0.6rem;
            }}
            .mp-section-header h2 {{
                margin: 0;
                font-size: 1.3rem;
            }}

            /* ── Module cards (brutalist grid) ── */
            .mp-module-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 1.2rem;
                margin: 0.8rem 0 1.2rem;
            }}
            .mp-module-card {{
                background: white;
                border: 3px solid #1e293b;
                border-radius: 1rem;
                padding: 1.5rem 1.3rem 1.3rem;
                box-shadow: 5px 5px 0 #1e293b;
                display: flex;
                flex-direction: column;
                transition: transform 0.12s ease, box-shadow 0.12s ease;
            }}
            .mp-module-card:hover {{
                transform: translate(-3px, -3px);
                box-shadow: 8px 8px 0 #1e293b;
            }}
            .mp-module-img-wrap {{
                width: 100%;
                height: 100px;
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 0.5rem;
                background: #f8fafc;
                border-radius: 0.6rem;
                border: 2px solid #e2e8f0;
                overflow: hidden;
            }}
            .mp-module-img-wrap img {{
                max-height: 80px;
                max-width: 90%;
                object-fit: contain;
            }}
            .mp-module-icon {{
                font-size: 2.2rem;
                margin-bottom: 0.3rem;
                line-height: 1;
            }}
            .mp-module-title {{
                font-size: 1rem;
                font-weight: 800;
                color: #0f172a;
                margin: 0 0 0.2rem;
                line-height: 1.2;
            }}
            .mp-module-desc {{
                font-size: 0.78rem;
                color: #64748b;
                line-height: 1.6;
                flex: 1;
                margin-bottom: 0.8rem;
            }}
            .mp-module-meta {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.4rem;
                align-items: center;
                margin-top: auto;
            }}
            .mp-module-status {{
                font-size: 0.65rem;
                font-weight: 800;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                padding: 0.2rem 0.5rem;
                border-radius: 0.4rem;
                border: 2px solid #1e293b;
                display: inline-flex;
                align-items: center;
                gap: 0.2rem;
                width: fit-content;
            }}
            .mp-module-status-ready {{
                background: #dcfce7;
                color: #166534;
            }}
            .mp-module-status-pending {{
                background: #fef3c7;
                color: #92400e;
            }}
            .mp-module-accuracy {{
                display: inline-flex;
                align-items: center;
                gap: 0.2rem;
                font-size: 0.65rem;
                font-weight: 800;
                padding: 0.2rem 0.5rem;
                border-radius: 0.4rem;
                background: #dbeafe;
                color: #1e40af;
                border: 2px solid #1e293b;
            }}

            /* ── Doctor card ── */
            .mp-doctor-card {{
                margin-bottom: 0.8rem;
                border: 3px solid #1e293b;
                background: white;
                padding: 1.1rem 1.3rem;
                border-radius: 1rem;
                box-shadow: 4px 4px 0 #1e293b;
            }}
            .mp-doctor-row {{
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 1rem;
                flex-wrap: wrap;
            }}
            .mp-doctor-label {{
                color: {PRIMARY};
                font-size: 0.72rem;
                font-weight: 800;
                letter-spacing: 0.08em;
                text-transform: uppercase;
            }}
            .mp-status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.35rem 0.7rem;
                border-radius: 0.5rem;
                font-size: 0.78rem;
                font-weight: 800;
                color: #065f46;
                background: #ccfbf1;
                border: 2px solid #1e293b;
            }}
            .mp-live-clock {{
                margin-top: 0.6rem;
                font-size: 0.85rem;
                font-weight: 700;
                color: {PRIMARY};
            }}

            /* ── Footer ── */
            .mp-footer {{
                text-align: center;
                color: #64748b;
                font-size: 0.75rem;
                margin-top: 2.5rem;
                padding-top: 1rem;
                border-top: 3px solid #1e293b;
                font-weight: 600;
            }}

            /* ── Disclaimer ── */
            .mp-disclaimer {{
                background: #fefce8;
                border: 3px solid #1e293b;
                border-radius: 0.8rem;
                padding: 0.8rem 1.1rem;
                color: #92400e;
                font-size: 0.82rem;
                margin-top: 1.2rem;
                font-weight: 600;
            }}

            /* ── Tabs stylin' ── */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                border-bottom: 3px solid #1e293b;
            }}
            .stTabs [data-baseweb="tab"] {{
                border-radius: 0.5rem 0.5rem 0 0 !important;
                font-weight: 700 !important;
                font-size: 0.85rem !important;
                padding: 0.4rem 1rem !important;
            }}

            /* ── Responsive ── */
            @media (max-width: 1024px) {{
                .mp-module-grid {{ grid-template-columns: repeat(2, 1fr); }}
            }}
            @media (max-width: 900px) {{
                .mp-stats-row {{ grid-template-columns: repeat(2, 1fr); }}
                .mp-welcome {{ flex-direction: column; text-align: center; }}
            }}
            @media (max-width: 640px) {{
                .mp-module-grid {{ grid-template-columns: 1fr; }}
                .mp-stats-row {{ grid-template-columns: 1fr; }}
                .mp-navbar {{ flex-direction: column; align-items: stretch; }}
                .mp-nav-links {{ justify-content: center; }}
            }}

            /* ── Streamlit overrides ── */
            .stSelectbox div[data-baseweb="select"] > div,
            .stNumberInput input,
            .stTextInput input {{
                border: 2px solid #1e293b !important;
                border-radius: 0.5rem !important;
            }}
            .stSelectbox div[data-baseweb="select"] > div:focus,
            .stNumberInput input:focus,
            .stTextInput input:focus {{
                border-color: {ACCENT} !important;
                box-shadow: 0 0 0 2px rgba(14,165,164,0.25) !important;
            }}
            [data-testid="stMetricValue"] {{
                font-weight: 800 !important;
                color: {PRIMARY} !important;
            }}
            .stProgress > div > div > div {{
                background-color: {ACCENT} !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_ist_time() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %b %Y • %H:%M:%S IST")


def get_doctor_availability_details() -> dict:
    doctor_info = st.session_state.get("doctor_availability")
    if doctor_info:
        return doctor_info

    default_info = {
        "name": "Dr. Aditya Kushwaha",
        "title": "Clinical availability",
        "description": "24/7 open for online consultation and AI-assisted assessment.",
        "status": "Open 24/7",
        "updated_at": get_ist_time(),
    }
    st.session_state["doctor_availability"] = default_info
    return default_info


def render_live_doctor_panel():
    if not st.session_state.get("logged_in", False):
        return

    doctor_info = get_doctor_availability_details()
    doctor_info["updated_at"] = get_ist_time()
    st.session_state["doctor_availability"] = doctor_info

    st.markdown(
        f"""
        <div class="mp-doctor-card">
            <div class="mp-doctor-row">
                <div>
                    <div class="mp-doctor-label">{doctor_info.get('title', 'Clinical availability')}</div>
                    <h3 style="margin:0.2rem 0 0.15rem;">{doctor_info.get('name', 'Dr. Aditya Kushwaha')}</h3>
                    <p style="margin:0; color:#475569; font-size:0.85rem;">{doctor_info.get('description', '24/7 open for online consultation and AI-assisted assessment.')}</p>
                </div>
                <div class="mp-status-pill">● {doctor_info.get('status', 'Open 24/7')}</div>
            </div>
            <div class="mp-live-clock">🕒 {doctor_info.get('updated_at', get_ist_time())}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def resolve_logo_asset(filename: str = "medipredict logo.png") -> Path:
    """Resolve an image asset from the shared assets folder."""
    asset_dir = Path(__file__).resolve().parent / "assets"
    candidates = [asset_dir / filename]

    normalized = filename.replace(" ", "_")
    if normalized != filename:
        candidates.append(asset_dir / normalized)

    if Path(filename).suffix:
        candidates.append(asset_dir / Path(filename).name)

    for path in candidates:
        if path.exists():
            return path

    return asset_dir / filename


def render_brand_logo(
    filename: str = "medipredict logo.png",
    width: str | None = None,
    wrapper_class: str = "mp-logo-wrap",
    **kwargs,
):
    """Display a logo from the assets folder when available.

    BUG FIX: the old signature took a `use_container_width` kwarg that was
    never read anywhere in this function, so callers passing
    `width="stretch"` (as every pages/*.py file does) had zero visual
    effect. `width` is now a real parameter:
      - "stretch"      -> logo fills 100% of its wrapper's width
      - any CSS value  -> e.g. "120px", "50%" -> applied directly
      - None (default) -> no inline width, falls back to the .mp-logo-wrap
                           CSS rules (used by the navbar)
    """
    logo_path = resolve_logo_asset(filename)
    if logo_path.exists():
        encoded = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
        mime = "image/png"

        if width == "stretch":
            img_style = "width:100%; height:auto;"
        elif width:
            img_style = f"width:{width}; height:auto;"
        else:
            img_style = ""

        html = f"""
        <div class="{wrapper_class}">
            <img src="data:{mime};base64,{encoded}" alt="{logo_path.name}" style="{img_style}" />
        </div>
        """
        st.markdown(html, unsafe_allow_html=True)
        return html
    return ""


def get_logo_base64(filename: str) -> str | None:
    """Return base64-encoded PNG data URI for a logo asset, or None."""
    logo_path = resolve_logo_asset(filename)
    if logo_path.exists():
        encoded = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return None


def render_navbar(current_page: str = "Home"):
    user = st.session_state.get("username", "")
    st.markdown(
        f"""
        <div class="mp-navbar">
            <div class="mp-navbar-left">
                <div>{render_brand_logo("medipredict logo.png", wrapper_class="mp-logo-wrap")}</div>
                <div>
                    <p class="mp-navbar-title">{BRAND_NAME}</p>
                    <p class="mp-navbar-sub">{BRAND_TAGLINE}</p>
                </div>
            </div>
            <div class="mp-nav-links">
                <a href="/">Home</a>
                <a href="/Heart_Disease">Heart</a>
                <a href="/Diabetes">Diabetes</a>
                <a href="/Kidney_Disease">Kidney</a>
                <a href="/Liver_Disease">Liver</a>
            </div>
            <a class="mp-nav-btn" href="#get-started">Get Started</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        f"""
        <div class="mp-footer">
            © 2026 {BRAND_NAME} · For educational / screening-support purposes only ·
            Not a substitute for professional medical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_login():
    """Call at the top of every protected page. Sends unauthenticated users
    back to the login screen on the main app.py entry point."""
    if not st.session_state.get("logged_in", False):
        st.warning("🔒 Please log in from the Home page to access this tool.")
        st.stop()


def do_login(username: str, password: str) -> bool:
    if username in DEMO_USERS and DEMO_USERS[username] == password:
        st.session_state["logged_in"] = True
        st.session_state["username"] = username
        st.session_state["doctor_availability"] = {
            "name": "Dr. Aditya Kushwaha",
            "title": "Clinical availability",
            "description": "24/7 open for online consultation and AI-assisted assessment.",
            "status": "Open 24/7",
            "updated_at": get_ist_time(),
        }
        return True
    return False


def do_logout():
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""
    st.session_state["doctor_availability"] = {}


def resolve_kidney_model_artifacts(base_dir=None):
    """Return the CKD model and metadata paths from the new project layout."""
    base_dir = Path(base_dir or Path(__file__).resolve().parent)
    preferred_model = base_dir / "models" / "kidney" / "ckd_final_model.pkl"
    preferred_meta = base_dir / "models" / "kidney" / "model_metadata.json"
    fallback_model = base_dir / "ckd_final_model.pkl"
    fallback_meta = base_dir / "model_metadata.json"

    if preferred_model.exists() and preferred_meta.exists():
        return preferred_model, preferred_meta
    if fallback_model.exists() and fallback_meta.exists():
        return fallback_model, fallback_meta
    return preferred_model, preferred_meta


def prepare_kidney_feature_frame(inputs, feature_names):
    """Build a dataframe that matches the trained CKD model feature order."""
    prepared = {}
    for feature in feature_names:
        if feature == "clinical_risk_flags":
            continue

        value = inputs.get(feature, 0)
        if feature in {"htn", "dm", "pe", "ane", "su"}:
            if isinstance(value, str):
                normalized = value.strip().lower()
                prepared[feature] = 1 if normalized in {"yes", "true", "1", "y", "present"} else 0
            elif isinstance(value, bool):
                prepared[feature] = int(value)
            else:
                prepared[feature] = 1 if float(value) != 0 else 0
        else:
            try:
                prepared[feature] = float(value)
            except (TypeError, ValueError):
                prepared[feature] = 0.0

    prepared["clinical_risk_flags"] = int(
        (prepared.get("al", 0) > 0)
        + (prepared.get("su", 0) > 0)
        + (prepared.get("htn", 0) == 1)
        + (prepared.get("dm", 0) == 1)
        + (prepared.get("pe", 0) == 1)
        + (prepared.get("ane", 0) == 1)
    )

    return pd.DataFrame([prepared])[feature_names]


def build_full_medical_report_pdf(report_data=None, patient_name=None):
    """Build a polished MediPredict AI PDF report for download."""
    report_data = report_data or {}
    patient_name = patient_name or st.session_state.get("username") or "Patient"

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0c4a6e"),
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#334155"),
    )
    header_style = ParagraphStyle(
        "HeaderStyle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f766e"),
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#0f172a"),
    )
    bold_style = ParagraphStyle(
        "BoldStyle",
        parent=styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
    )

    story = []
    story.append(Paragraph(f"{BRAND_NAME.upper()} REPORT", title_style))
    story.append(Paragraph("Comprehensive Multi-Disease Clinical Screening Summary", subtitle_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Patient / Subject: {patient_name}", bold_style))
    story.append(Paragraph(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    story.append(Paragraph("Report ID: MED-" + datetime.now().strftime('%Y%m%d%H%M%S'), body_style))
    story.append(Spacer(1, 12))

    doctor_info = st.session_state.get("doctor_availability")
    if doctor_info:
        story.append(Paragraph("Clinical Availability", header_style))
        story.append(Paragraph(f"Doctor: {doctor_info.get('name', 'Dr. Aditya Kushwaha')}", body_style))
        story.append(Paragraph(f"Status: {doctor_info.get('status', 'Open 24/7')}", body_style))
        story.append(Paragraph(f"Note: {doctor_info.get('description', '24/7 open for online consultation and AI-assisted assessment.')}", body_style))
        story.append(Paragraph(f"Updated: {doctor_info.get('updated_at', get_ist_time())}", body_style))
        story.append(Spacer(1, 10))

    disease_order = [
        ("heart", "Heart Disease"),
        ("diabetes", "Diabetes"),
        ("kidney", "Kidney Disease"),
        ("liver", "Liver Disease"),
    ]
    table_data = [["Disease", "Result", "Probability", "Clinical Note"]]
    row_risk_levels = []
    for key, label in disease_order:
        item = report_data.get(key, {})
        status = item.get("status", "Not assessed")
        probability = item.get("probability", "Not available")
        summary = item.get("summary", "No result recorded in this session.")
        table_data.append([label, status, str(probability), summary])
        row_risk_levels.append(item.get("risk_level"))

    table = Table(table_data, repeatRows=1, colWidths=[120, 90, 90, 220])
    table_style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for i, risk_level in enumerate(row_risk_levels, start=1):
        if risk_level == "high":
            row_color = colors.HexColor("#fee2e2")
            text_color = colors.HexColor("#991b1b")
        elif risk_level == "low":
            row_color = colors.HexColor("#dcfce7")
            text_color = colors.HexColor("#166534")
        else:
            row_color = colors.HexColor("#f1f5f9")
            text_color = colors.HexColor("#475569")
        table_style_commands.append(("BACKGROUND", (0, i), (-1, i), row_color))
        table_style_commands.append(("TEXTCOLOR", (1, i), (1, i), text_color))
        table_style_commands.append(("FONTNAME", (1, i), (1, i), "Helvetica-Bold"))

    table.setStyle(TableStyle(table_style_commands))
    story.append(Paragraph("Assessment Summary", header_style))
    story.append(Spacer(1, 8))
    story.append(table)
    story.append(Spacer(1, 14))

    high_risk_count = sum(1 for item in report_data.values() if item.get("risk_level") == "high")
    if high_risk_count:
        summary_text = (
            f"This screening summary indicates {high_risk_count} elevated-risk assessment(s). "
            "These results should be reviewed by a licensed healthcare provider for confirmation and follow-up."
        )
    else:
        summary_text = (
            "No elevated-risk results were recorded in this session. Continue routine monitoring and consult a clinician if symptoms change."
        )
    story.append(Paragraph("Clinical Interpretation", header_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Important Notice", header_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"This document is generated by {BRAND_NAME} for screening-support purposes only and is not a definitive medical diagnosis.", body_style))
    story.append(Paragraph("Consult a licensed healthcare professional for diagnosis, treatment decisions, and clinical care.", body_style))

    doc.build(story)
    return buffer.getvalue()


def render_full_medical_report_download(button_label="📄 Download MediPredict AI Report (PDF)", file_name="medipredict_ai_report.pdf"):
    """Render a download button for the consolidated PDF report."""
    st.session_state.setdefault("medical_report_data", {})
    pdf_bytes = build_full_medical_report_pdf(
        report_data=st.session_state.get("medical_report_data", {}),
        patient_name=st.session_state.get("username") or "Patient",
    )
    st.download_button(
        label=button_label,
        data=pdf_bytes,
        file_name=file_name,
        mime="application/pdf",
        use_container_width=True,
    )
