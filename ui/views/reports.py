"""Reports (FR-REP-01, FR-REP-02): one-click PDF diagnostic report per machine."""
import streamlit as st

from ui import components as ui

ui.setup_page("Reports", "Download a PDF diagnostic report: health summary, RUL trend, SHAP drivers, alert history "
              "and the ROI / downtime cost comparison.")
ui.require("reports")
c = ui.client()
v = ui.version()
fleet = ui.load_fleet(c, c.mode, v)
roi_saved = st.session_state.get("roi_inputs", {})

left, right = st.columns([2, 3], gap="large")
with left:
    mid = ui.machine_picker(fleet)
    preds = ui.load_predictions(c, c.mode, v, mid)
    if not preds.empty:
        first, last = preds["predicted_at"].min().date(), preds["predicted_at"].max().date()
        period = st.date_input("Report period (from – to)", value=(first, last), key=f"rep_period_{mid}",
                               help="Limits the RUL trend and alert history (GET /reports/machines/{id}?from&to).")
    else:
        period = ()
    date_from = period[0] if len(period) > 0 else None
    date_to = period[1] if len(period) > 1 else date_from
    st.markdown("**ROI assumptions** (pre-filled from the Sensitivity Analysis page)")
    downtime = st.number_input("Downtime cost per hour (USD)", 0.0,
                               value=float(roi_saved.get("downtime_cost_per_hour", 5000.0)), step=500.0)
    hours = st.number_input("Unplanned downtime avoided (h)", 0.0,
                            value=float(roi_saved.get("avoided_downtime_hours", 48.0)), step=4.0)
    maint = st.number_input("Planned maintenance cost (USD)", 0.0,
                            value=float(roi_saved.get("maintenance_cost", 15000.0)), step=1000.0)
    repair = st.number_input("Unplanned repair cost (USD)", 0.0,
                             value=float(roi_saved.get("unplanned_repair_cost", 60000.0)), step=5000.0)
    if st.button("Generate PDF report", type="primary", width="stretch"):
        roi = {"downtime_cost_per_hour": downtime, "avoided_downtime_hours": hours,
               "maintenance_cost": maint, "unplanned_repair_cost": repair}
        with st.spinner("Building the report…"):
            pdf = ui.call(c.get_report, mid, roi=roi, date_from=date_from, date_to=date_to)
        if pdf:
            st.session_state["report"] = (mid, pdf)

with right:
    rep = st.session_state.get("report")
    if rep and rep[0] == mid:
        name = fleet.set_index("machine_id").loc[mid, "name"]
        st.success(f"Report ready for {name} ({len(rep[1]) / 1024:.0f} KB).")
        st.download_button("⬇ Download PDF", rep[1], file_name=f"HexaMind_report_{name}.pdf",
                           mime="application/pdf", width="stretch")
        try:
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(rep[1])
            for i in range(len(doc)):
                st.image(doc[i].render(scale=1.3).to_pil(), caption=f"Page {i + 1}", width="stretch")
        except ImportError:
            st.caption("Install pypdfium2 to preview the PDF here.")
    else:
        st.info("Choose a machine and click **Generate PDF report**.")
