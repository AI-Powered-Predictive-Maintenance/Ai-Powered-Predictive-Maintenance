"""Shared Streamlit pieces: client/session state, cached loaders, styling, Plotly charts."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from reports.labels import (BAND_BLUE, SERIES_BLUE, SEVERITY_COLOR, SEVERITY_ICON,  # noqa: E402
                            SEVERITY_LABEL, aggregate_by_sensor, sensor_label)
from ui.api_client import RemoteClient, can, fetch_all, get_client  # noqa: E402
from ui.local_backend import ApiError  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
h1 {font-size: 1.7rem !important; font-weight: 650 !important;}
h3 {font-size: 1.05rem !important; font-weight: 600 !important; margin-top: .4rem;}
.hm-badge {display:inline-flex; align-items:center; gap:.35rem; padding:.12rem .55rem; border-radius:999px;
           font-size:.8rem; font-weight:600; border:1px solid rgba(11,11,11,.10); background:#fff; color:#191919;}
.hm-dot {font-size:.8rem;}
.hm-sub {color:#666; font-size:.88rem; margin-top:-.6rem; margin-bottom:.8rem;}
.hm-mode {font-size:.78rem; color:#666;}
.hm-note {color:#666; font-size:.8rem;}
div[data-testid="stMetric"] {background:#fff; border:1px solid rgba(11,11,11,.10); border-radius:10px;
           padding:.7rem .9rem;}
div[data-testid="stMetricLabel"] p {font-size:.8rem; color:#666;}
</style>
"""


# ---------------------------------------------------------------------- client & state
@st.cache_resource(show_spinner="Loading models and fleet data…")
def _client(api_url: str, token: str):
    return get_client(api_url or "", token or None)


def client():
    return _client(st.session_state.get("api_url", os.getenv("HEXAMIND_API_URL", "")),
                   st.session_state.get("api_token", os.getenv("HEXAMIND_API_TOKEN", "")))


ROLES = ("operator", "engineer", "admin")


def current_user() -> dict | None:
    """Signed-in user {username, role}. Local mode: a demo user whose role is picked in the sidebar."""
    c = client()
    if c.mode == "local":
        return {"username": "local.demo", "role": st.session_state.get("demo_role", "engineer")}
    user = st.session_state.get("user")
    if user is None and getattr(c, "token", None):
        try:
            user = c.me()
            st.session_state["user"] = user
        except ApiError:
            return None
    return user


def role() -> str | None:
    user = current_user()
    return (user or {}).get("role")


def allowed(permission: str) -> bool:
    return can(role(), permission)


def sign_in(api_url: str, username: str = "", password: str = "", token: str = "") -> str | None:
    """Check the API and get a token (POST /auth/login or an existing JWT + GET /auth/me).

    Returns an error message, or None on success (session state is updated).
    """
    try:
        rc = RemoteClient(api_url, token or None)
        try:
            rc.health()
        except ApiError as err:
            offline = err.code == "API_UNREACHABLE" or err.status in (404, 502, 503, 504) \
                or "ngrok" in (err.message or "").lower()
            if offline:
                _client.clear()  # drop the cached "Connected" client so the app stops showing a dead API
                return (f"The API at {api_url} is offline or not reachable. Start the backend and the ngrok "
                        "tunnel, then try again, or click 'Continue in local mode'.")
            raise
        if username and password:
            data = rc.login(username, password)
            user = data.get("user") or rc.me()
        elif token:
            user = rc.me()
        else:
            return "Enter a username and password, or a JWT token."
    except ApiError as err:
        return f"{err.code}: {err.message}"
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    st.session_state.update(api_url=api_url, api_token=rc.token, user=user)
    bump()
    return None


def sign_out(keep_url: bool = True):
    for k in ("api_token", "user"):
        st.session_state.pop(k, None)
    if not keep_url:
        st.session_state["api_url"] = ""  # "" (not missing) so HEXAMIND_API_URL is not used again
    bump()


def needs_login() -> bool:
    c = client()
    return c.mode == "remote" and current_user() is None


def version() -> int:
    return st.session_state.setdefault("data_version", 0)


def bump():
    """Invalidate cached reads after a write (acknowledge, threshold change, ...)."""
    st.session_state["data_version"] = version() + 1


def setup_page(title: str, subtitle: str | None = None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="hm-sub">{subtitle}</div>', unsafe_allow_html=True)


def call(fn, *args, **kwargs):
    """Run an API call and show the error envelope nicely."""
    try:
        return fn(*args, **kwargs)
    except ApiError as err:
        st.error(f"{err.code}: {err.message}")
        return None


# ---------------------------------------------------------------------- cached loaders
@st.cache_data(ttl=60, show_spinner=False)
def load_fleet(_c, mode: str, v: int) -> pd.DataFrame:
    """GET /machines (all pages). Fills optional fields so every page can rely on them."""
    df = pd.DataFrame(fetch_all(_c.list_machines))
    if df.empty:
        return df
    if "name" not in df:
        df["name"] = df["machine_id"].map(lambda m: f"Machine-{int(m):03d}")
    for col, default in (("status", "running"), ("latest_rul", None), ("latest_failure_probability", None),
                         ("latest_severity", "unknown"), ("open_alerts", 0)):
        if col not in df:
            df[col] = default
    for col in ("latest_rul", "latest_failure_probability"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("latest_rul_low", "latest_rul_high"):  # not in the Stage 4 fleet item -> no range shown
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else df["latest_rul"]
    df["latest_severity"] = df["latest_severity"].fillna("unknown")
    df["open_alerts"] = pd.to_numeric(df["open_alerts"], errors="coerce").fillna(0).astype(int)
    df["status"] = df["status"].fillna("running")
    return df


@st.cache_data(ttl=60, show_spinner=False)
def load_machine(_c, mode: str, v: int, machine_id: int) -> dict:
    return _c.get_machine(machine_id)


@st.cache_data(ttl=60, show_spinner=False)
def load_predictions(_c, mode: str, v: int, machine_id: int) -> pd.DataFrame:
    df = pd.DataFrame(fetch_all(_c.get_predictions, machine_id))
    if not df.empty:
        df["predicted_at"] = pd.to_datetime(df["predicted_at"], utc=True)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_explanation(_c, mode: str, v: int, prediction_id: int, top_k: int = 0,
                     method: str = "shap") -> dict | None:
    """GET /predictions/{id}/explanation. top_k=0 -> every feature (aggregated per sensor in the UI)."""
    try:
        return _c.get_explanation(prediction_id, method=method, top_k=top_k)
    except ApiError:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_alerts(_c, mode: str, v: int, machine_id=None) -> pd.DataFrame:
    df = pd.DataFrame(fetch_all(_c.list_alerts, machine_id=machine_id))
    if not df.empty:
        if "status" not in df:
            df["status"] = "new"
        df["status"] = df["status"].fillna("new")
        if "message" not in df:
            df["message"] = ""
    return df


@st.cache_data(ttl=60, show_spinner=False)
def load_thresholds(_c, mode: str, v: int) -> list[dict]:
    return _c.list_thresholds().get("items", [])


@st.cache_data(ttl=300, show_spinner=False)
def load_sensor_history(_c, mode: str, v: int, machine_id: int, sensors: tuple) -> pd.DataFrame:
    return _c.sensor_history(machine_id, list(sensors))


# ---------------------------------------------------------------------- small UI bits
def badge(severity: str) -> str:
    sev = severity if severity in SEVERITY_LABEL else "unknown"
    return (f'<span class="hm-badge"><span class="hm-dot" style="color:{SEVERITY_COLOR[sev]}">'
            f'{SEVERITY_ICON[sev]}</span>{SEVERITY_LABEL[sev]}</span>')


def severity_text(sev: str) -> str:
    return f"{SEVERITY_ICON.get(sev, '')} {SEVERITY_LABEL.get(sev, sev)}"



def machine_picker(fleet: pd.DataFrame, key: str = "machine_id", label: str = "Machine") -> str:
    ids = fleet.sort_values("machine_id")["machine_id"].astype(str).tolist()

    names = dict(zip(
        fleet["machine_id"].astype(str),
        fleet["name"]
    ))

    sevs = dict(zip(
        fleet["machine_id"].astype(str),
        fleet["latest_severity"]
    ))

    qp = st.query_params.get("machine")
    if qp and qp in ids:
        st.session_state[key] = qp

    current = st.session_state.get(key, ids[0])
    if current not in ids:
        current = ids[0]

    chosen = st.selectbox(
        label,
        ids,
        index=ids.index(current),
        format_func=lambda i: f"{names[i]}  ·  {severity_text(sevs[i])}",
        key=f"{key}_select"
    )

    st.session_state[key] = chosen
    st.query_params["machine"] = str(chosen)

    return chosen



def open_machine(machine_id):
    try:
        st.session_state["machine_id"] = int(machine_id)
    except (ValueError, TypeError):
        st.session_state["machine_id"] = str(machine_id)


# ---------------------------------------------------------------------- charts
def _base_layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=12), legend=dict(orientation="h", y=1.08, x=0,
                                                                    font=dict(color=INK_2)), **kw)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK_2),
                     title_font=dict(color=INK_2))
    return fig


def rul_trend_chart(preds: pd.DataFrame, thresholds: list[dict], height: int = 330,
                    highlight_ts=None) -> go.Figure:
    fig = go.Figure()
    x = preds["predicted_at"]
    fig.add_trace(go.Scatter(x=x, y=preds["rul_high"], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=preds["rul_low"], fill="tonexty", fillcolor="rgba(157,200,247,0.45)",
                             line=dict(width=0), name="90 % range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=preds["rul"], mode="lines", line=dict(color=SERIES_BLUE, width=2), name="Predicted RUL",
        customdata=preds[["rul_low", "rul_high", "failure_probability", "severity"]].values,
        hovertemplate="<b>%{y:.0f} cycles</b> (range %{customdata[0]:.0f}–%{customdata[1]:.0f})"
                      "<br>failure prob. %{customdata[2]:.0%} · %{customdata[3]}<br>%{x|%d %b %H:%M}<extra></extra>"))
    rul_t = next((t for t in thresholds if t.get("metric") == "rul"), None)
    if rul_t:
        for key, sev in (("warning_value", "warning"), ("critical_value", "critical")):
            fig.add_hline(y=rul_t[key], line=dict(color=SEVERITY_COLOR[sev], width=1, dash="dash"),
                          annotation_text=f"{SEVERITY_LABEL[sev]} ≤ {rul_t[key]:.0f}",
                          annotation_position="top left", annotation_font=dict(size=11, color=INK_2))
    if highlight_ts is not None:
        fig.add_vline(x=highlight_ts, line=dict(color=INK_2, width=1, dash="dot"))
    fig.update_yaxes(title="RUL (cycles)", range=[0, 130])
    return _base_layout(fig, height, hovermode="x unified")


def shap_bar_chart(rows: list[dict], top: int = 6, height: int | None = None) -> go.Figure:
    rows = rows[:top][::-1]
    vals = [r["contribution"] for r in rows]
    fig = go.Figure(go.Bar(
        x=vals, y=[r["label"] for r in rows], orientation="h", customdata=[r["description"] for r in rows],
        marker=dict(color=[SEVERITY_COLOR["critical"] if v < 0 else SERIES_BLUE for v in vals],
                    line=dict(width=0)),
        text=[f"{v:+.1f}" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=11),
        hovertemplate="%{customdata}<br><b>%{x:+.2f} cycles</b><extra></extra>"))
    lim = max([abs(v) for v in vals] + [1]) * 1.45
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=AXIS, showgrid=True, gridcolor=GRID,
                     title="Effect on predicted RUL (cycles)")
    fig.update_yaxes(showgrid=False)
    return _base_layout(fig, height or 60 + 38 * len(rows), bargap=0.35, showlegend=False)


def sensor_trend_chart(history: pd.DataFrame, sensors: list[str], height: int = 300) -> go.Figure:
    """Small multiples: one panel per sensor (different units -> never a shared/dual axis)."""
    from plotly.subplots import make_subplots
    n = max(len(sensors), 1)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[sensor_label(s, long=True) for s in sensors])
    for i, s in enumerate(sensors, start=1):
        if s not in history:
            continue
        fig.add_trace(go.Scatter(x=history["timestamp"], y=history[s], mode="lines",
                                 line=dict(color=SERIES_BLUE, width=1.5), name=sensor_label(s),
                                 hovertemplate="%{y:.3f}<br>%{x|%d %b %H:%M}<extra></extra>"), row=i, col=1)
    fig.update_annotations(font=dict(size=12, color=INK_2), x=0, xanchor="left")
    return _base_layout(fig, max(height, 170 * n), showlegend=False)


def tornado_chart(rows: list[dict], height: int | None = None) -> go.Figure:
    rows = rows[::-1]
    labels = [sensor_label(r["sensor_type"]) for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=[r["rul_minus"] for r in rows], orientation="h", name="Sensor − step",
                         marker=dict(color="#6a4ce2"), hovertemplate="%{y}<br>−step: %{x:+.2f} cycles<extra></extra>"))
    fig.add_trace(go.Bar(y=labels, x=[r["rul_plus"] for r in rows], orientation="h", name="Sensor + step",
                         marker=dict(color="#f47230"), hovertemplate="%{y}<br>+step: %{x:+.2f} cycles<extra></extra>"))
    fig.update_xaxes(title="Change in predicted RUL (cycles)", zeroline=True, zerolinecolor=AXIS,
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return _base_layout(fig, height or 70 + 30 * len(rows), barmode="overlay", bargap=0.3)


def risk_bar_chart(fleet: pd.DataFrame, n: int = 15) -> go.Figure:
    top = fleet.dropna(subset=["latest_rul"]).nsmallest(n, "latest_rul").iloc[::-1]
    top = top.assign(latest_rul_low=top["latest_rul_low"].fillna(top["latest_rul"]),
                     latest_rul_high=top["latest_rul_high"].fillna(top["latest_rul"]),
                     latest_failure_probability=top["latest_failure_probability"].fillna(0))
    fig = go.Figure(go.Bar(
        x=top["latest_rul"], y=top["name"], orientation="h",
        marker=dict(color=[SEVERITY_COLOR[s] for s in top["latest_severity"]], line=dict(width=0)),
        error_x=dict(type="data", symmetric=False, array=top["latest_rul_high"] - top["latest_rul"],
                     arrayminus=top["latest_rul"] - top["latest_rul_low"], color=INK_2, thickness=1, width=3),
        customdata=top[["latest_rul_low", "latest_rul_high", "latest_failure_probability", "latest_severity"]].values,
        hovertemplate="<b>%{y}</b><br>RUL %{x:.0f} (range %{customdata[0]:.0f}–%{customdata[1]:.0f})"
                      "<br>failure prob. %{customdata[2]:.0%} · %{customdata[3]}<extra></extra>"))
    fig.update_xaxes(title="Predicted RUL (cycles) with 90 % range", range=[0, 130], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return _base_layout(fig, 60 + 24 * len(top), bargap=0.35, showlegend=False)


def explanation_rows(exp: dict | None) -> list[dict]:
    if not exp:
        return []
    return aggregate_by_sensor(exp.get("all_contributions") or exp.get("contributions", []))


def mode_banner():
    c = client()
    if c.mode == "local":
        reason = getattr(c, "fallback_reason", None)
        st.sidebar.markdown(
            '<div class="hm-mode">● <b>Local mode</b> – '
            + (f"{reason}. " if reason else "API not connected. ")
            + 'Data comes from the trained GRU model on the 100 FD001 test engines. Anomaly score shows '
              'n/a until the Autoencoder is served.</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown(f'<div class="hm-mode">● <b>Connected</b> to {c.base_url}</div>',
                            unsafe_allow_html=True)


def require(permission: str):
    """Stop the page with a clear message when the role lacks a permission (RBAC, NFR-SEC-01)."""
    if not allowed(permission):
        st.warning(f"Your role ({role() or 'not signed in'}) cannot use this screen. "
                   "Ask an engineer or admin.")
        st.stop()
