"""HexaMind Streamlit app - entry point.

Run from the repository root:
    streamlit run ui/app.py

Optional environment variables (API integration):
    HEXAMIND_API_URL       e.g. http://localhost:8000/api/v1
    HEXAMIND_API_TOKEN     JWT bearer token, or
    HEXAMIND_API_USER / HEXAMIND_API_PASSWORD  to log in with POST /auth/login
The URL and credentials can also be entered on the Sign-in page / in the sidebar.
Without an API (or if it is down) the app runs in local mode on the trained models.

Pages live in ui/views/ (Stage 4, section 10): fleet.py, machine.py, xai.py, whatif.py,
alerts.py, reports.py. The menu adapts to the role (operator / engineer / admin).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="HexaMind · Predictive Maintenance", page_icon="⚙️", layout="wide")

from ui import components as ui  # noqa: E402
from ui.local_backend import ApiError  # noqa: E402

PAGES = {
    "fleet": st.Page("views/fleet.py", title="Fleet Overview", icon=":material/dashboard:", default=True),
    "machine": st.Page("views/machine.py", title="Machine Detail", icon=":material/precision_manufacturing:"),
    "xai": st.Page("views/xai.py", title="XAI Insights", icon=":material/insights:"),
    "whatif": st.Page("views/whatif.py", title="Sensitivity Analysis", icon=":material/tune:"),
    "alerts": st.Page("views/alerts.py", title="Alerts & Thresholds", icon=":material/notifications_active:"),
    "reports": st.Page("views/reports.py", title="Reports", icon=":material/picture_as_pdf:"),
    "assistant": st.Page("views/assistant.py", title="Assistant", icon=":material/chat:"),
}
# permission needed to see each page (Stage 4 roles); "read" = every signed-in role
PAGE_PERMISSION = {"fleet": "read", "machine": "read", "alerts": "read",
                   "xai": "explanations", "whatif": "simulations", "reports": "reports", "assistant": "read"}

if ui.needs_login():
    nav = st.navigation([st.Page("views/login.py", title="Sign in", icon=":material/login:", default=True)])
else:
    visible = {k: p for k, p in PAGES.items() if ui.allowed(PAGE_PERMISSION[k])}
    nav = st.navigation({
        "Monitor": [visible[k] for k in ("fleet", "machine", "xai") if k in visible],
        "Analyse & act": [visible[k] for k in ("whatif", "alerts", "reports", "assistant") if k in visible],
    })

with st.sidebar:
    st.markdown("### ⚙️ HexaMind")
    st.caption("AI-powered predictive maintenance · decision support only")
    ui.mode_banner()
    c = ui.client()
    if c.mode == "local":
        st.selectbox("Demo role (local mode)", ui.ROLES, key="demo_role", index=1,
                     help="Local mode has no login. Pick a role to see what operators, engineers and "
                          "admins can do (Stage 4 RBAC).")
    else:
        user = ui.current_user()
        if user:
            st.markdown(f"Signed in as **{user.get('username', '?')}** · {user.get('role', '?')}")
            if st.button("Sign out", width="stretch"):
                ui.sign_out()
                st.rerun()
    with st.expander("API connection"):
        url = st.text_input("API base URL", value=st.session_state.get("api_url", ""),
                            placeholder="http://localhost:8000/api/v1")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        token = st.text_input("…or JWT token", type="password")
        b1, b2 = st.columns(2)
        if b1.button("Connect", width="stretch"):
            if not url.strip():
                st.error("Enter the API base URL.")
            else:
                err = ui.sign_in(url.strip(), username.strip(), password, token.strip())
                if err:
                    st.error(err)
                else:
                    st.rerun()
        if b2.button("Local mode", width="stretch"):
            ui.sign_out(keep_url=False)
            st.rerun()
    if st.button("↻ Refresh data", width="stretch"):
        st.cache_data.clear()
        ui.bump()
        st.rerun()

try:
    nav.run()
except ApiError as err:
    if err.status == 401:  # token expired (60 min) or revoked -> back to sign-in
        ui.sign_out()
        st.session_state["login_notice"] = "Your session has expired. Please sign in again."
        st.rerun()
    elif err.status == 403:
        st.warning(f"Your role is not allowed to do this ({err.code}).")
    else:
        st.error(f"API error {err.status} {err.code}: {err.message}")
