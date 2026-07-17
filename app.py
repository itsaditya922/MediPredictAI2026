import sys
from pathlib import Path
import streamlit as st

# Ensure parent directory mapping
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Clean static import from the common dashboard module
from mp_common import (
    inject_global_css, render_navbar, render_footer,
    render_live_doctor_panel, do_login,
    BRAND_NAME, DEMO_USERS, get_logo_base64
)

st.set_page_config(
    page_title=f"{BRAND_NAME} | Clinical Portal",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Apply global premium layout styles
inject_global_css()

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
    st.session_state["username"] = ""

# ============================================================
# PREMIUM CENTRALIZED LOGIN STATE
# ============================================================
if not st.session_state["logged_in"]:
    _, center_col, _ = st.columns([1, 1.1, 1])
    
    with center_col:
        st.write("<div style='margin-top: 80px;'></div>", unsafe_allow_html=True)
        
        logo_base64 = get_logo_base64("medipredict logo.png")
        if logo_base64:
            st.markdown(
                f"""
                <div style="text-align: center; margin-bottom: 20px;">
                    <img src="{logo_base64}" style="height: 60px; width: auto;" />
                </div>
                """, 
                unsafe_allow_html=True
            )
            
        st.markdown(
            f"""
            <div style="text-align: center; margin-bottom: 28px;">
                <h2 style="margin: 0; font-size: 1.6rem;">MediPredict AI Portal</h2>
                <p style="color: #64748b; font-size: 0.88rem; margin: 4px 0 0 0;">Secure multi-disease predictive screening dashboard</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Safe self-contained HTML card container wrapper
        st.markdown(
            """
            <div class="mp-card" style="padding: 24px; margin-bottom: 16px;">
            """, 
            unsafe_allow_html=True
        )
        
        username = st.text_input("Physician ID / Username", key="login_user", placeholder="Enter username")
        password = st.text_input("Security Token / Password", type="password", key="login_pass", placeholder="Enter password")
        
        st.write("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        login_clicked = st.button("Authenticate Account", use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        if login_clicked:
            if do_login(username, password):
                st.success("Authentication validated. Initializing secure terminal...")
                st.rerun()
            else:
                st.error("Access Denied: Invalid credentials.")
                
        with st.expander("Authorized Demo Credentials Matrix"):
            for u, p in DEMO_USERS.items():
                st.code(f"ID: {u.ljust(8)} | Key: {p}", language=None)

    render_footer()
    st.stop()

# ============================================================
# AUTHENTICATED SYSTEM DASHBOARD
# ============================================================
render_navbar("Dashboard")

user_name = st.session_state.get("username", "Clinician")

st.markdown(
    f"""
    <div class="mp-welcome">
        <h1>Welcome back, Operator {user_name.title()}</h1>
        <p>System Online. All machine learning screening vectors are fully active and calibrated.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Render live status component
render_live_doctor_panel()

st.markdown(
    """
    <div id="modules" style="margin: 32px 0 16px 0;">
        <h2 style="font-size: 1.4rem; margin-bottom: 4px;">Active Screening Directories</h2>
        <p style="color: #64748b; font-size: 0.88rem; margin: 0;">Select a vector framework below to initiate patient diagnostics screening.</p>
    </div>
    """,
    unsafe_allow_html=True
)

modules = [
    {
        "key": "heart", 
        "title": "Heart Disease Vector", 
        "page": "1_Heart_Disease.py", 
        "logo": "Gemini_Generated_Image_ndyha7ndyha7ndyh.png"
    },
    {
        "key": "diabetes", 
        "title": "Diabetes Vector", 
        "page": "2_Diabetes.py", 
        "logo": "Gemini_Generated_Image_4qhhx94qhhx94qhh.png"
    },
    {
        "key": "kidney", 
        "title": "Kidney Disease Vector", 
        "page": "3_Kidney_Disease.py", 
        "logo": "Gemini_Generated_Image_47i1az47i1az47i1.png"
    },
    {
        "key": "liver", 
        "title": "Liver Disease Vector", 
        "page": "4_Liver_Disease.py", 
        "logo": "Gemini_Generated_Image_rjrjl5rjrjl5rjrj.png"
    },
]

# Render clean layout containers avoiding broken unclosed div wrappers
cols = st.columns(4)
for col, m in zip(cols, modules):
    with col:
        with st.container(border=True):
            img_uri = get_logo_base64(m["logo"])
            if img_uri:
                st.markdown(
                    f"""
                    <div style="height: 110px; display: flex; align-items: center; justify-content: center; margin-bottom: 12px;">
                        <img src="{img_uri}" style="max-height: 100%; max-width: 100%; object-fit: contain; border-radius: 6px;" />
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    """
                    <div style="height: 110px; width: 100%; background: #f1f5f9; border-radius: 6px; display: flex; align-items: center; justify-content: center; color: #94a3b8; font-size: 0.8rem; margin-bottom: 12px;">
                        Image Missing
                    </div>
                    """, 
                    unsafe_allow_html=True
                )

            st.markdown(f"<h4 style='font-size: 1rem; margin: 0 0 14px 0; color: #0c4a6e; text-align: center;'>{m['title']}</h4>", unsafe_allow_html=True)
            
            # Module launch handler execution line
            if st.button("Launch Framework", key=f"btn_{m['key']}", use_container_width=True):
                prefix = m["page"].split("_")[0] + "_"
                pages_dir = Path(__file__).resolve().parent / "pages"
                matched_file = None
                
                if pages_dir.exists():
                    for file in pages_dir.glob("*.py"):
                        if file.name.startswith(prefix):
                            matched_file = file
                            break
                
                if matched_file:
                    st.switch_page(f"pages/{matched_file.name}")
                else:
                    st.error(f"Target module path '{prefix}' could not be mapped.")

# Professional Engineering Affiliation Banner & Regulatory Statement
st.markdown(
    """
    <div style="margin-top: 2.5rem; border-top: 1px solid #e2e8f0; padding-top: 1.5rem;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 16px;">
            <div style="flex: 2; min-width: 300px;">
                <p style="font-size: 0.78rem; color: #64748b; line-height: 1.5; margin: 0;">
                    <strong>Regulatory Compliance Policy Statement:</strong> Diagnostic risk estimations rendered by these analytical engines are designed strictly to complement downstream specialist physician evaluation frameworks. Automated metrics do not serve as standalone clinical definitions.
                </p>
            </div>
            <div style="flex: 1; min-width: 250px; text-align: right;">
                <p style="font-size: 0.82rem; color: #475569; margin: 0; font-weight: 500;">
                    Architected & Developed by: <span style="color: #0284c7; font-weight: 600;">Aditya Kushwaha</span>
                </p>
                <p style="font-size: 0.75rem; color: #94a3b8; margin: 2px 0 0 0;">
                    Department of Computer Science & Engineering<br>Greater Noida Engineering College Collective
                </p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_footer()