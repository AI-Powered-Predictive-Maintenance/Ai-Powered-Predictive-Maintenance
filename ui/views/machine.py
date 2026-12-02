"""Machine Detail (FR-UI-01, FR-UI-02): RUL trend with range, severity, top SHAP drivers, alerts."""
import streamlit as st

from ui import components as ui

ui.setup_page("Machine Detail", "RUL trend, risk and the sensors driving it – one click from the fleet table.")
c = ui.client()
v = ui.version()
fleet = ui.load_fleet(c, c.mode, v)

if fleet.empty:
    st.info("No machines available. Please add machines through the API first.")
    st.stop()

mid = ui.machine_picker(fleet)

detail = ui.load_machine(c, c.mode, v, mid)
preds = ui.load_predictions(c, c.mode, v, mid)
thresholds = ui.load_thresholds(c, c.mode, v)
latest = detail.get("latest_prediction")
alerts = ui.load_alerts(c, c.mode, v, mid)
open_alerts = alerts[alerts["status"] != "closed"] if not alerts.empty else alerts

if ui.allowed("predictions"):
    if st.button("Run new prediction", help="POST /machines/{id}/predictions on the latest 30-cycle window"):
        res = ui.call(c.create_prediction, mid)
        if res is not None:
            st.toast(f"New prediction: RUL {res['rul']:.0f} cycles ({res['severity']})")
            ui.bump()
            st.rerun()
if not latest:
    st.info("No prediction yet for this machine. An engineer can run one with **Run new prediction**.")
    st.stop()

# ------------------------------------------------------------------ header KPIs
st.markdown(f"#### {detail['machine']['name']} &nbsp; {ui.badge(latest['severity'])}", unsafe_allow_html=True)
k = st.columns(5)
k[0].metric("Predicted RUL", f"{latest['rul']:.0f} cycles",
            help="Remaining useful life from the active model (GRU), capped at 125 cycles.")
k[1].metric("90 % range", f"{latest['rul_low']:.0f} – {latest['rul_high']:.0f}")
k[2].metric("Failure probability", f"{latest['failure_probability']:.0%}", help="Probability that RUL ≤ 30 cycles.")
k[3].metric("Anomaly score", "n/a" if latest.get("anomaly_score") is None else f"{latest['anomaly_score']:.2f}",
            help="Autoencoder reconstruction error in [0, 1]. Shown when the backend serves the Autoencoder.")
k[4].metric("Open alerts", len(open_alerts))

# ------------------------------------------------------------------ RUL trend + XAI
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("RUL trend")
    if preds.empty:
        st.info("No predictions yet for this machine.")
    else:
        st.plotly_chart(ui.rul_trend_chart(preds, thresholds), width="stretch", config=ui.PLOT_CONFIG)
    if c.mode == "local" and detail.get("label_rul_at_last_cycle") is not None:
        st.markdown(f'<div class="hm-note">Evaluation aid (local mode): the official FD001 label for this '
                    f'engine\'s last cycle is <b>{detail["label_rul_at_last_cycle"]:.0f}</b> cycles.</div>',
                    unsafe_allow_html=True)
with right:
    st.subheader("Why? – top sensor drivers")
    exp = ui.load_explanation(c, c.mode, v, latest["prediction_id"]) if ui.allowed("explanations") else None
    rows = ui.explanation_rows(exp)
    if not ui.allowed("explanations"):
        st.info("SHAP drivers are available to engineers and admins.")
    elif rows:
        st.plotly_chart(ui.shap_bar_chart(rows, top=5), width="stretch", config=ui.PLOT_CONFIG)
        top3 = ", ".join(f"**{r['label']}** ({r['contribution']:+.1f})" for r in rows[:3])
        st.markdown(f"Top 3 drivers: {top3}. <span class='hm-note'>Red bars lower the predicted RUL "
                    f"(push toward failure). Explained model: {exp.get('explained_model', 'active model')}.</span>",
                    unsafe_allow_html=True)
        if st.button("Open full XAI view →", key="to_xai"):
            st.switch_page("views/xai.py")
    else:
        st.info("No explanation available for the latest prediction.")

# ------------------------------------------------------------------ sensors
st.subheader("Sensor trends")
default = [r["sensor"] for r in rows if r["sensor"].startswith("sensor_")][:3] or ["sensor_11", "sensor_4", "sensor_12"]
options = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
chosen = st.multiselect("Sensors (default: top SHAP drivers)", options, default=[s for s in default if s in options],
                        format_func=lambda s: ui.sensor_label(s, long=True), max_selections=4)
if chosen:
    hist = ui.load_sensor_history(c, c.mode, v, mid, tuple(chosen))
    st.plotly_chart(ui.sensor_trend_chart(hist, chosen), width="stretch", config=ui.PLOT_CONFIG)

# ------------------------------------------------------------------ alerts of this machine
st.subheader("Alerts for this machine")
if alerts.empty:
    st.success("No alerts raised for this machine.")
else:
    for a in alerts.to_dict("records"):
        with st.container(border=True):
            a1, a2, a3, a4 = st.columns([5, 1.3, 1.3, 1.6])
            a1.markdown(f"{ui.badge(a['severity'])} &nbsp; **#{a['alert_id']}** · {a['message']}<br>"
                        f"<span class='hm-note'>created {str(a['created_at'])[:16].replace('T', ' ')} · "
                        f"status <b>{a['status']}</b></span>", unsafe_allow_html=True)
            if a2.button("Acknowledge", key=f"ack_{a['alert_id']}", disabled=a["status"] != "new"):
                if ui.call(c.acknowledge_alert, a["alert_id"]) is not None:
                    ui.bump(); st.rerun()
            if a3.button("Escalate", key=f"esc_{a['alert_id']}", disabled=a["status"] not in ("new", "acknowledged")):
                if ui.call(c.escalate_alert, a["alert_id"], "Escalated from machine detail") is not None:
                    ui.bump(); st.rerun()
            if a4.button("Manage in Alerts →", key=f"go_{a['alert_id']}"):
                st.session_state["alert_focus"] = int(a["alert_id"])
                st.switch_page("views/alerts.py")
