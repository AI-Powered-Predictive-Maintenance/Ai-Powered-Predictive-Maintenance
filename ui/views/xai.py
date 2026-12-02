"""XAI Insights (FR-UI-02): SHAP explanation of any prediction, sensor- and feature-level."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reports.labels import SEVERITY_COLOR, SERIES_BLUE
from ui import components as ui

ui.setup_page("XAI Insights", "Which sensors push the predicted RUL up or down, for any prediction in the machine's history.")
ui.require("explanations")
c = ui.client()
v = ui.version()
fleet = ui.load_fleet(c, c.mode, v)

top = st.columns([2, 3, 1.3])
with top[0]:
    mid = ui.machine_picker(fleet)
preds = ui.load_predictions(c, c.mode, v, mid)
if preds.empty:
    st.info("No predictions for this machine yet.")
    st.stop()

with top[1]:
    labels = [f"{t:%d %b %H:%M} · RUL {r:.0f} · {ui.severity_text(s)}"
              for t, r, s in zip(preds["predicted_at"], preds["rul"], preds["severity"])]
    idx = st.select_slider("Prediction", options=list(range(len(preds))), value=len(preds) - 1,
                           format_func=lambda i: labels[i], key=f"xai_pred_{mid}")
with top[2]:
    method = st.radio("Method", ["shap", "lime"], horizontal=True, format_func=str.upper, key="xai_method",
                      help="SHAP: exact TreeSHAP (primary). LIME: local linear surrogate, for comparison.")
pred = preds.iloc[idx]
exp = ui.load_explanation(c, c.mode, v, int(pred["prediction_id"]), top_k=0, method=method)
if not exp:
    st.warning("The explanation service did not return a result for this prediction.")
    st.stop()
rows = ui.explanation_rows(exp)

k = st.columns(4)
k[0].metric("Predicted RUL (active model)", f"{pred['rul']:.0f} cycles")
k[1].metric("Severity", ui.severity_text(pred["severity"]))
k[2].metric("Explained model output", f"{exp.get('model_output', 0):.0f} cycles",
            help=exp.get("explained_model", ""))
k[3].metric("Base value (average engine)", f"{exp.get('base_value', 0):.0f} cycles")
if method == "lime" and exp.get("fidelity_r2") is not None:
    st.caption(f"LIME surrogate fit R² = {exp['fidelity_r2']:.2f} (closer to 1 = the local linear model "
               f"follows the explained model well). LIME is less stable than SHAP; use it as a cross-check.")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader(f"Sensor contributions ({method.upper()})")
    st.plotly_chart(ui.shap_bar_chart(rows, top=8), width="stretch", config=ui.PLOT_CONFIG)
with right:
    st.subheader("From average engine to this prediction")
    shown = rows[:7]
    rest = sum(r["contribution"] for r in rows[7:])
    measures = ["absolute"] + ["relative"] * (len(shown) + 1) + ["total"]
    xs = ["Base value"] + [r["label"] for r in shown] + ["Other sensors", "Prediction"]
    ys = [exp["base_value"]] + [r["contribution"] for r in shown] + [rest, 0]
    fig = go.Figure(go.Waterfall(
        x=xs, y=ys, measure=measures, connector=dict(line=dict(color="#c2c2c2", width=1)),
        increasing=dict(marker=dict(color=SERIES_BLUE)), decreasing=dict(marker=dict(color=SEVERITY_COLOR["critical"])),
        totals=dict(marker=dict(color="#666666")), texttemplate="%{delta:+.1f}", textposition="outside",
        hovertemplate="%{x}: %{y:+.2f}<extra></extra>"))
    fig.update_yaxes(title="RUL (cycles)")
    st.plotly_chart(ui._base_layout(fig, 380, showlegend=False), width="stretch", config=ui.PLOT_CONFIG)

st.subheader("Feature-level detail")
feat = pd.DataFrame(exp.get("all_contributions") or exp["contributions"]).head(15)
if "value" not in feat:
    feat["value"] = None
feat["Sensor"] = feat["feature"].map(lambda f: ui.sensor_label(f.split("_rolling")[0].split("_ewma")[0], long=True))
col = f"{method.upper()} (cycles)"
st.dataframe(feat[["feature", "Sensor", "contribution", "value"]].rename(
                 columns={"feature": "Feature", "contribution": col, "value": "Scaled value"}),
             hide_index=True, width="stretch",
             column_config={col: st.column_config.NumberColumn(format="%+.3f")})
st.markdown(
    f'<div class="hm-note">Method: {exp.get("explained_model", method.upper())}. Each engineered feature (latest '
    'value, 30-cycle rolling mean, rolling std, EWMA) gets a contribution; the charts above add them up per '
    'physical sensor. Negative values lower the predicted RUL, i.e. move the engine toward failure.</div>',
    unsafe_allow_html=True)
