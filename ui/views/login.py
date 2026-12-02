"""Sign-in (Stage 4, Figure 7.1): POST /auth/login, then the menu adapts to the role."""
import streamlit as st

from ui import components as ui

ui.setup_page("Sign in", "HexaMind API connection. Operators, engineers and admins see different screens.")
c = ui.client()
if notice := st.session_state.pop("login_notice", None):
    st.warning(notice)

left, _ = st.columns([2, 3])
with left:
    with st.form("login"):
        url = st.text_input("API base URL", value=st.session_state.get("api_url", getattr(c, "base_url", "")))
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        with st.expander("Use an existing JWT token instead"):
            token = st.text_input("JWT token", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        err = ui.sign_in(url.strip(), username.strip(), password, token.strip())
        if err:
            st.error(err)
        else:
            st.rerun()
    if st.button("Continue in local mode (no API)", width="stretch"):
        ui.sign_out(keep_url=False)
        st.rerun()
    st.caption("The token is valid for 60 minutes; after that you are asked to sign in again.")
