"""Fleet Overview Dashboard (FR-UI-01): status of every machine, entry point to the others."""
import streamlit as st

from ui import components as ui

ui.setup_page("Fleet Overview", "Health of every monitored machine. Click a row to open its detail page.")
c = ui.client()
fleet = ui.load_fleet(c, c.mode, ui.version())
if fleet.empty:
    st.info("No machines returned by the API.")
    st.stop()

# ------------------------------------------------------------------ KPI row
counts = fleet["latest_severity"].value_counts()
k = st.columns(5)
k[0].metric("Machines", len(fleet))
k[1].metric("■ Critical", int(counts.get("critical", 0)))
k[2].metric("▲ Warning", int(counts.get("warning", 0)))
k[3].metric("● Normal", int(counts.get("normal", 0)))
k[4].metric("Open alerts", int(fleet["open_alerts"].sum()))

# ------------------------------------------------------------------ filters (one row)
f1, f2, f3, f4 = st.columns([3, 2, 2, 2])
sev_options = [s for s in ("critical", "warning", "normal", "unknown") if s in set(fleet["latest_severity"])]
sev_filter = f1.multiselect("Severity", sev_options, default=sev_options, format_func=ui.severity_text)
status_options = sorted(fleet["status"].unique())
status_filter = f2.multiselect("Machine status", status_options, default=status_options)
sort_by = f3.selectbox("Sort by", ["Lowest RUL first", "Highest failure probability", "Machine name"])
search = f4.text_input("Search machine", placeholder="e.g. 031")

view = fleet[fleet["latest_severity"].isin(sev_filter) & fleet["status"].isin(status_filter)]
if search:
    view = view[view["name"].str.contains(search, case=False, regex=False)]
view = {
    "Lowest RUL first": lambda d: d.sort_values("latest_rul", na_position="last"),
    "Highest failure probability": lambda d: d.sort_values(
        "latest_failure_probability", ascending=False, na_position="last"
    ),
    "Machine name": lambda d: d.sort_values("name"),
}[sort_by](view)


def _range(lo, hi) -> str:
    if lo != lo or hi != hi:  # NaN -> no prediction / range not provided by the API
        return "—"
    return f"{lo:.0f}–{hi:.0f}"


left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader(f"Machines ({len(view)})")
    table = view.assign(
        Severity=view["latest_severity"].map(ui.severity_text),
        RUL=view["latest_rul"].round(0).fillna(0).astype(int),
        Range=[_range(lo, hi) for lo, hi in zip(view["latest_rul_low"], view["latest_rul_high"])],
        Prob=view["latest_failure_probability"] * 100,
    )[["machine_id", "name", "status", "Severity", "RUL", "Range", "Prob", "open_alerts"]]
    event = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=520,
        on_select="rerun",
        selection_mode="single-row",
        key="fleet_table",
        column_config={
            "machine_id": None,
            "name": st.column_config.TextColumn("Machine"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "Severity": st.column_config.TextColumn("Severity"),
            "RUL": st.column_config.ProgressColumn("Predicted RUL (cycles)", min_value=0, max_value=125, format="%d"),
            "Range": st.column_config.TextColumn("90 % range", width="small"),
            "Prob": st.column_config.NumberColumn("Failure prob.", format="%.0f%%"),
            "open_alerts": st.column_config.NumberColumn("Alerts", width="small"),
        },
    )
    if event and event.selection.rows:
        ui.open_machine(str(table.iloc[event.selection.rows[0]]["machine_id"]))

with right:
    st.subheader("Highest risk – lowest predicted RUL")
    st.plotly_chart(ui.risk_bar_chart(fleet, 15), width="stretch", config=ui.PLOT_CONFIG)
    st.markdown(
        '<div class="hm-note">Bars show the predicted RUL; whiskers show the 90 % range. '
        "Colour = severity (also given in the table).</div>",
        unsafe_allow_html=True,
    )