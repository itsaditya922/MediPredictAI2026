"""
mp_common.py
Shared config, styling and authentication helpers for MediPredict AI.
"""
import base64
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st

DEMO_USERS = {
    "admin": "admin123",
    "doctor": "doctor123",
    "patient": "patient123",
}

BRAND_NAME = "MediPredict AI"
BRAND_TAGLINE = "Multi-disease AI risk screening, in one place."
PRIMARY = "#0c4a6e"      
ACCENT = "#0ea5e9"       
BG_COLOR = "#f8fafc"     

def inject_global_css():
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
            .stApp {{
                background: {BG_COLOR};
                color: #1e293b;
                font-family: 'Inter', system-ui, sans-serif;
            }}
            #MainMenu, footer, [data-testid="stHeader"] {{
                visibility: hidden;
                display: none;
            }}
            h1, h2, h3, h4 {{
                font-family: 'Inter', sans-serif;
                font-weight: 700;
                color: {PRIMARY} !important;
            }}
            .mp-card {{
                background: white;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 24px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
                margin-bottom: 20px;
            }}
            .stButton>button {{
                background: {PRIMARY} !important;
                color: white !important;
                border: 1px solid {PRIMARY} !important;
                border-radius: 8px !important;
                padding: 10px 20px !important;
                font-weight: 600 !important;
                transition: all 0.2s ease !important;
            }}
            .stButton>button:hover {{
                background: {ACCENT} !important;
                border-color: {ACCENT} !important;
            }}
            .mp-navbar {{
                display: flex;
                align-items: center;
                background: white;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 16px 28px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
                margin-bottom: 24px;
                width: 100%;
                justify-content: flex-start;
            }}
            .mp-navbar-left {{
                display: flex;
                align-items: center;
                gap: 14px;
            }}
            .mp-logo-wrap img {{
                height: 40px;
                width: auto;
                object-fit: contain;
                display: block;
            }}
            .mp-navbar-brand-text {{
                display: flex;
                flex-direction: column;
            }}
            .mp-navbar-title {{
                color: {PRIMARY} !important;
                font-size: 1.3rem;
                font-weight: 700;
                margin: 0 !important;
                line-height: 1.2;
                letter-spacing: -0.03em;
            }}
            .mp-navbar-sub {{
                color: #64748b !important;
                font-size: 0.82rem;
                font-weight: 500;
                margin: 0 !important;
            }}
            .mp-welcome {{
                background: linear-gradient(135deg, #0c4a6e 0%, #075985 100%);
                border-radius: 12px;
                padding: 28px 32px;
                color: white !important;
                margin-bottom: 20px;
            }}
            .mp-welcome h1 {{ color: white !important; margin: 0 0 6px 0 !important; }}
            .mp-welcome p {{ color: #e0f2fe !important; margin: 0 !important; }}
            .mp-doctor-card {{
                background: white;
                border: 1px solid #e2e8f0;
                padding: 20px;
                border-radius: 12px;
                margin-bottom: 24px;
            }}
            .mp-status-pill {{
                padding: 6px 12px;
                border-radius: 20px;
                font-size: 0.82rem;
                font-weight: 600;
                color: #047857;
                background: #ecfdf5;
                border: 1px solid #a7f3d0;
            }}
            .mp-disclaimer {{
                background: #fffbeb;
                border: 1px solid #fef3c7;
                border-radius: 8px;
                padding: 12px 16px;
                color: #b45309;
                font-size: 0.85rem;
                margin-top: 24px;
            }}
            .mp-footer {{
                text-align: center;
                color: #94a3b8;
                font-size: 0.8rem;
                margin-top: 40px;
                padding-top: 20px;
                border-top: 1px solid #e2e8f0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

def get_ist_time() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %b %Y • %H:%M:%S IST")

def render_live_doctor_panel():
    if not st.session_state.get("logged_in", False):
        return
    st.markdown(
        f"""
        <div class="mp-doctor-card">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
                <div>
                    <div style="color: #64748b; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.05em; margin-bottom: 4px;">CLINICAL AVAILABILITY</div>
                    <h3 style="margin: 0 0 4px 0; font-size: 1.2rem;">Dr. Aditya Kushwaha</h3>
                    <p style="margin: 0; color: #475569; font-size: 0.88rem;">24/7 open for online consultation and AI-assisted assessment.</p>
                </div>
                <div style="text-align: right;">
                    <div class="mp-status-pill">● Available Online</div>
                    <div style="margin-top: 6px; font-size: 0.82rem; color: #64748b;">🕒 {get_ist_time()}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def get_logo_base64(filename: str) -> str | None:
    logo_path = Path(__file__).resolve().parent / "assets" / filename
    if logo_path.exists():
        encoded = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return None

def render_navbar(current_page: str = "Home"):
    logo_data_uri = get_logo_base64("medipredict logo.png")
    logo_img_tag = f'<img src="{logo_data_uri}" alt="Logo" />' if logo_data_uri else ""
    st.markdown(
        f"""
        <div class="mp-navbar">
            <div class="mp-navbar-left">
                <div class="mp-logo-wrap">{logo_img_tag}</div>
                <div class="mp-navbar-brand-text" style="margin-left: 4px;">
                    <p class="mp-navbar-title">{BRAND_NAME}</p>
                    <p class="mp-navbar-sub">{BRAND_TAGLINE}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_footer():
    st.markdown('<div class="mp-footer">© 2026 MediPredict AI · Certified Clinical Workflow Secure</div>', unsafe_allow_html=True)

def require_login():
    if not st.session_state.get("logged_in", False):
        st.warning("🔒 Please log in from the Home page to access this tool.")
        st.stop()

def do_login(username: str, password: str) -> bool:
    if username in DEMO_USERS and DEMO_USERS[username] == password:
        st.session_state["logged_in"] = True
        st.session_state["username"] = username
        return True
    return False

# ============================================================
# ABSOLUTE COMPATIBILITY LAYER FOR LEGACY CODES
# ============================================================
def render_brand_logo(*args, **kwargs):
    """Fallback function to force the legacy sub-pages to run smoothly."""
    render_navbar()

    # Place this at the very bottom of mp_common.py
def render_brand_logo(*args, **kwargs):
    """Fallback function to force legacy sub-pages to run smoothly."""
    render_navbar()