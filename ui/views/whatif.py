"""Sensitivity Analysis / Digital-twin What-If simulator (FR-UI-04) with the ROI calculator (FR-REP-02).

Acceptance (Stage 3): the predicted RUL and anomaly score update dynamically when the sliders
change, without modifying live telemetry. Every slider change calls
POST /machines/{id}/simulations, which runs in a sandbox and stores nothing.
"""
import plotly.graph_objects as go
import streamlit as st

from reports.labels import SEVERITY_COLOR, SERIES_BLUE
from reports.roi import roi_breakdown
from ui import components as ui
from ui.api_client import training_ranges

ui.setup_page("Sensitivity Analysis", "Change sensor inputs in a sandbox and see how the predicted RUL, anomaly "
              "score and the maintenance business case respond. Live data is never modified.")
ui.require("simulations")
c = ui.client()
v = ui.version()
fleet = ui.load_fleet(c, c.mode, v)
mid = ui.machine_picker(fleet)
detail = ui.load_machine(c, c.mode, v, mid)
ranges = {k: r for k, r in training_ranges().items() if k.startswith("sensor_") and r[1] > r[0]}
readings = detail.get("latest_readings") or {}


@st.cache_data(ttl=600, show_spinner=False, max_entries=500)
def run_simulation(_c, mode: str, v: int, machine_id: int, adjustments: tuple) -> dict | None:
    """Cached per (machine, adjustments) so moving a slider back is instant."""
    adj = [{"sensor_type": s, "mode": m, "value": val} for s, m, val in adjustments]
    return _c.simulate(machine_id, adj)


def fmt_score(x):
    return "n/a" if x is None else f"{x:.2f}"


tab_whatif, tab_sweep = st.tabs(["What-if scenario", "Sensitivity sweep (all sensors)"])

# ------------------------------------------------------------------ what-if
with tab_whatif:
    ctl, res_col = st.columns([2, 3], gap="large")
    with ctl:
        st.markdown("**1. Adjust sensors** – results update as soon as a slider moves")
        sensors = st.multiselect("Sensors to change", list(ranges), default=["sensor_11", "sensor_4"],
                                 format_func=lambda s: ui.sensor_label(s, long=True), max_selections=4,
                                 key="whatif_sensors")
        mode = st.radio("Adjustment", ["offset", "scale", "set"], horizontal=True, key="whatif_mode",
                        format_func={"offset": "Offset (+/−)", "scale": "Scale (×)", "set": "Set value"}.get,
                        help="Applied to the last 30 cycles of the input window (Stage 4 API: set | offset | scale).")
        adjustments = []
        for s in sensors:
            low, high = ranges[s]
            span = high - low
            cur = readings.get(s)
            label = ui.sensor_label(s, long=True) + (f" · now {cur:.2f}" if cur is not None else "")
            if mode == "offset":
                val = st.slider(label, -round(0.5 * span, 4), round(0.5 * span, 4), 0.0,
                                step=round(span / 100, 5) or 0.001, key=f"adj_off_{s}",
                                help=f"Training range {low} – {high}. 0 = no change.")
                changed = val != 0
            elif mode == "scale":
                val = st.slider(label, 0.95, 1.05, 1.0, step=0.001, format="×%.3f", key=f"adj_scale_{s}",
                                help="Multiply the reading. 1.000 = no change.")
                changed = val != 1.0
            else:
                default = float(min(max(cur if cur is not None else (low + high) / 2, low), high))
                val = st.slider(label, float(low), float(high), default, step=round(span / 100, 5) or 0.001,
                                key=f"adj_set_{s}_{mid}", help="Replace the reading with this value.")
                changed = cur is None or abs(val - cur) > 1e-9
            if changed:
                adjustments.append((s, mode, float(val)))
        if st.button("Reset sliders"):
            for key in list(st.session_state):
                if key.startswith("adj_"):
                    del st.session_state[key]
            st.rerun()

    with res_col:
        try:
            res = run_simulation(c, c.mode, v, mid, tuple(adjustments))
        except ui.ApiError as err:
            st.error(f"{err.code}: {err.message}")
            res = None
        if res:
            b, s, d = res["baseline"], res["simulated"], res["delta"]
            k = st.columns(2) + st.columns(2)  # 2 x 2 so the values are never truncated
            k[0].metric("Baseline RUL (sandbox)", f"{b['rul']:.0f} cycles",
                        help=f"range {b['rul_low']:.0f}–{b['rul_high']:.0f}")
            k[1].metric("Scenario RUL", f"{s['rul']:.0f} cycles", delta=f"{d['rul']:+.1f} cycles")
            k[2].metric("Failure probability", f"{s['failure_probability']:.0%}",
                        delta=f"{d['failure_probability'] * 100:+.1f} pts", delta_color="inverse")
            da = d.get("anomaly_score")
            k[3].metric("Anomaly score", fmt_score(s.get("anomaly_score")),
                        delta=None if da is None else f"{da:+.2f}", delta_color="inverse",
                        help="Autoencoder score in [0, 1]; n/a until the backend serves the Autoencoder.")
            st.markdown(f"Scenario severity: {ui.badge(s['severity'])}", unsafe_allow_html=True)

            fig = go.Figure()
            for name, item, color in (("Baseline", b, "#666666"), ("Scenario", s, SERIES_BLUE)):
                fig.add_trace(go.Bar(
                    y=[name], x=[item["rul"]], orientation="h", marker=dict(color=color), name=name,
                    error_x=dict(type="data", symmetric=False, array=[item["rul_high"] - item["rul"]],
                                 arrayminus=[item["rul"] - item["rul_low"]], color="#191919", thickness=1, width=4),
                    hovertemplate=f"{name}: %{{x:.1f}} cycles<extra></extra>"))
            th = next((t for t in ui.load_thresholds(c, c.mode, v) if t["metric"] == "rul"), None)
            if th:
                fig.add_vline(x=th["critical_value"], line=dict(color=SEVERITY_COLOR["critical"], dash="dash", width=1))
                fig.add_vline(x=th["warning_value"], line=dict(color=SEVERITY_COLOR["warning"], dash="dash", width=1))
            fig.update_xaxes(range=[0, 130], title="Predicted RUL (cycles) with 90 % range")
            st.plotly_chart(ui._base_layout(fig, 200, showlegend=False, bargap=0.45), width="stretch",
                            config=ui.PLOT_CONFIG)
            st.caption("No sensor changed – scenario equals baseline." if not adjustments else
                       f"{len(adjustments)} adjustment(s) applied in the sandbox · stored: "
                       f"{'no' if not res.get('stored') else 'yes'}")

    # ROI calculator (FR-REP-02) - updates live with the inputs
    st.markdown("#### 2. Maintenance business case (ROI)")
    r = st.columns(4)
    downtime = r[0].number_input("Downtime cost per hour (USD)", 0.0, value=5000.0, step=500.0, key="roi_dt")
    hours = r[1].number_input("Unplanned downtime avoided (h)", 0.0, value=48.0, step=4.0, key="roi_h")
    maint = r[2].number_input("Planned maintenance cost (USD)", 0.0, value=15000.0, step=1000.0, key="roi_m")
    repair = r[3].number_input("Unplanned repair cost (USD)", 0.0, value=60000.0, step=5000.0, key="roi_r")
    prob = res["simulated"]["failure_probability"] if res else None
    roi = roi_breakdown(downtime_cost_per_hour=downtime, avoided_downtime_hours=hours,
                        maintenance_cost=maint, unplanned_repair_cost=repair, failure_probability=prob)
    st.session_state["roi_inputs"] = {"downtime_cost_per_hour": downtime, "avoided_downtime_hours": hours,
                                      "maintenance_cost": maint, "unplanned_repair_cost": repair}
    rk = st.columns(4)
    rk[0].metric("Cost of unplanned failure", f"${roi['unplanned_failure_cost']:,.0f}")
    rk[1].metric("Cost of planned maintenance", f"${roi['planned_maintenance_cost']:,.0f}")
    rk[2].metric("Net savings", f"${roi['net_savings']:,.0f}",
                 delta=f"ROI {roi['roi_percent']:.0f} %" if roi.get("roi_percent") is not None else None)
    if "expected_savings" in roi:
        rk[3].metric("Risk-weighted savings", f"${roi['expected_savings']:,.0f}",
                     help=f"failure probability of the scenario ({roi['failure_probability']:.0%}) × unplanned "
                          "cost − planned cost")
    st.dataframe(
        [{"Cost item": row[0], "Unplanned failure (USD)": row[1], "Planned maintenance (USD)": row[2]}
         for row in roi["rows"]], hide_index=True, width="stretch",
        column_config={"Unplanned failure (USD)": st.column_config.NumberColumn(format="$%,.0f"),
                       "Planned maintenance (USD)": st.column_config.NumberColumn(format="$%,.0f")})
    st.caption("The same inputs are pre-filled on the Reports page for the PDF cost-comparison table.")

# ------------------------------------------------------------------ sweep
with tab_sweep:
    st.markdown("Each sensor is shifted down and up by the same share of its training range, one at a time, "
                "and the model is re-run. Longer bars = the prediction is more sensitive to that sensor.")
    a, b_ = st.columns([2, 1])
    step = a.slider("Step size (% of training range)", 2, 50, 10, step=2)
    go_btn = b_.button("Run sensitivity sweep", type="primary", width="stretch")
    key = f"sweep_{mid}_{step}"
    if go_btn:
        with st.spinner("Re-running the model for every sensor…"):
            rows = ui.call(c.sensitivity, mid, step / 100)
        if rows:
            st.session_state[key] = rows
    if key in st.session_state:
        rows = st.session_state[key]
        st.plotly_chart(ui.tornado_chart(rows), width="stretch", config=ui.PLOT_CONFIG)
        top = rows[0]
        st.markdown(f"Most sensitive: **{ui.sensor_label(top['sensor_type'], long=True)}** – "
                    f"{top['rul_minus']:+.1f} / {top['rul_plus']:+.1f} cycles for a ±{step} % change.")
        with st.expander("Table view"):
            st.dataframe([{"Sensor": ui.sensor_label(r["sensor_type"], long=True), "Step": r["offset"],
                           "RUL change (−step)": r["rul_minus"], "RUL change (+step)": r["rul_plus"]}
                          for r in rows], hide_index=True, width="stretch")
