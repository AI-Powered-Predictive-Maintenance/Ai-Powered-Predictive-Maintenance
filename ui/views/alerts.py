"""Alert & Threshold Management (FR-UI-03): acknowledge / escalate / log repair; edit thresholds."""
import pandas as pd
import streamlit as st

from ui import components as ui

ui.setup_page("Alerts & Thresholds", "Work the alert queue and tune the limits that decide warning and critical.")
c = ui.client()
v = ui.version()
alerts = ui.load_alerts(c, c.mode, v)
fleet = ui.load_fleet(c, c.mode, v)
_names = dict(zip(fleet["machine_id"].astype(str), fleet["name"])) if not fleet.empty else {}


def names(m) -> str:
    key = str(m)
    if key in _names:
        return str(_names[key])
    try:
        return f"Machine-{int(key):03d}"
    except (ValueError, TypeError):
        return key

tab_alerts, tab_thr = st.tabs(["Alert queue", "Thresholds"])

with tab_alerts:
    if alerts.empty:
        st.success("No alerts.")
    else:
        status_counts = alerts["status"].value_counts()
        k = st.columns(4)
        for col, s in zip(k, ("new", "acknowledged", "escalated", "closed")):
            col.metric(s.capitalize(), int(status_counts.get(s, 0)))

        f1, f2, f3 = st.columns([2, 2, 2])
        sev = f1.multiselect("Severity", ["critical", "warning"], default=["critical", "warning"],
                             format_func=ui.severity_text)
        stat = f2.multiselect("Status", ["new", "acknowledged", "escalated", "closed"],
                              default=["new", "acknowledged", "escalated"])
        mach = f3.text_input("Machine", placeholder="e.g. 031")
        view = alerts[alerts["severity"].isin(sev) & alerts["status"].isin(stat)]
        if mach:
            view = view[view["machine_id"].map(names).str.contains(mach, case=False, regex=False)
                        | (view["machine_id"].astype(str) == mach.lstrip("0"))]

        left, right = st.columns([3, 2], gap="large")
        with left:
            table = view.assign(Severity=view["severity"].map(ui.severity_text),
                                Machine=view["machine_id"].map(names),
                                Created=pd.to_datetime(view["created_at"]).dt.strftime("%d %b %H:%M"))
            event = st.dataframe(
                table[["alert_id", "Created", "Machine", "Severity", "status", "message"]], hide_index=True,
                width="stretch", height=480, on_select="rerun", selection_mode="single-row", key="alert_tbl",
                column_config={"alert_id": st.column_config.NumberColumn("#", format="%d"),
                               "status": "Status", "message": st.column_config.TextColumn("Message", width="large")})
            if event and event.selection.rows:
                st.session_state["alert_focus"] = int(table.iloc[event.selection.rows[0]]["alert_id"])

        with right:
            focus = st.session_state.get("alert_focus")
            if focus is None and not view.empty:
                focus = int(view.iloc[0]["alert_id"])
            if focus is None:
                st.info("Select an alert.")
            else:
                info = ui.call(c.get_alert, focus)
                if info:
                    a = info["alert"]
                    st.markdown(f"#### Alert #{a['alert_id']} &nbsp; {ui.badge(a['severity'])}", unsafe_allow_html=True)
                    st.markdown(f"{a['message']}<br><span class='hm-note'>Status <b>{a['status']}</b> · "
                                f"created {str(a['created_at'])[:16].replace('T', ' ')}</span>", unsafe_allow_html=True)
                    if ui.allowed("explanations") and a.get("prediction_id") is not None:
                        rows = ui.explanation_rows(ui.load_explanation(c, c.mode, v, int(a["prediction_id"])))
                        if rows:
                            st.markdown("Top 3 sensor drivers (SHAP): " + ", ".join(
                                f"**{r['label']}** ({r['contribution']:+.1f})" for r in rows[:3]))
                    b1, b2, b3 = st.columns(3)
                    if b1.button("Acknowledge", disabled=a["status"] != "new" or not ui.allowed("acknowledge"),
                                 width="stretch"):
                        if ui.call(c.acknowledge_alert, a["alert_id"]) is not None:
                            ui.bump(); st.rerun()
                    if b3.button("Machine →", width="stretch"):
                        ui.open_machine(a["machine_id"])
                    with st.popover("Escalate", width="stretch",
                                    disabled=a["status"] not in ("new", "acknowledged") or not ui.allowed("escalate")):
                        note = st.text_input("Note", key="esc_note")
                        if st.button("Confirm escalation", type="primary"):
                            if ui.call(c.escalate_alert, a["alert_id"], note or None) is not None:
                                ui.bump(); st.rerun()
                    with st.expander("Log maintenance action (closes the alert)", expanded=False):
                        with st.form(f"maint_{a['alert_id']}"):
                            atype = st.selectbox("Action", ["inspection", "repair", "replacement", "false_alarm"])
                            desc = st.text_area("Description", placeholder="What was done")
                            if st.form_submit_button("Save action",
                                                     disabled=a["status"] == "closed" or not ui.allowed("maintenance")):
                                if ui.call(c.create_maintenance_action, a["alert_id"], atype, desc) is not None:
                                    ui.bump(); st.rerun()
                    st.markdown("**Status history**")
                    hist = pd.DataFrame(info["status_history"])
                    for col in ("changed_at", "status", "changed_by", "note"):
                        if col not in hist:
                            hist[col] = None
                    hist["changed_at"] = pd.to_datetime(hist["changed_at"]).dt.strftime("%d %b %H:%M")
                    hist = hist[["changed_at", "status", "changed_by", "note"]].fillna("—")
                    hist.columns = ["When", "Status", "By", "Note"]
                    st.dataframe(hist, hide_index=True, width="stretch")

with tab_thr:
    can_edit = ui.allowed("thresholds")
    st.markdown("Engineers can change the limits. Saving writes an audit row and the new limits apply to every "
                "classification from now on." + ("" if can_edit else " **Read-only for your role.**"))
    thresholds = ui.load_thresholds(c, c.mode, v)
    for t in thresholds:
        metric = t["metric"]
        is_rul = metric == "rul"
        with st.container(border=True):
            st.markdown(f"**{'Remaining useful life (cycles) – lower is worse' if is_rul else 'Failure probability – higher is worse' if metric == 'failure_probability' else metric}**"
                        f" · scope: {'global' if t.get('machine_id') is None else 'machine ' + str(t['machine_id'])}")
            with st.form(f"thr_{t['threshold_id']}"):
                cols = st.columns([1, 1, 2, 1])
                if is_rul:
                    w = cols[0].number_input("▲ Warning when RUL ≤", 0.0, 125.0, float(t["warning_value"]), 1.0)
                    cr = cols[1].number_input("■ Critical when RUL ≤", 0.0, 125.0, float(t["critical_value"]), 1.0)
                else:
                    w = cols[0].number_input("▲ Warning when ≥", 0.0, 1.0, float(t["warning_value"]), 0.05)
                    cr = cols[1].number_input("■ Critical when ≥", 0.0, 1.0, float(t["critical_value"]), 0.05)
                reason = cols[2].text_input("Reason for change", key=f"reason_{t['threshold_id']}")
                cols[3].markdown("<br>", unsafe_allow_html=True)
                if cols[3].form_submit_button("Save", type="primary", width="stretch", disabled=not can_edit):
                    if not reason.strip():
                        st.warning("Please give a reason – it is stored in the audit log.")
                    elif ui.call(c.update_threshold, t["threshold_id"], w, cr, reason.strip()) is not None:
                        st.cache_data.clear(); ui.bump(); st.rerun()
            st.caption(f"Last changed by {t.get('updated_by') or 'system default'} · {str(t.get('updated_at', ''))[:16].replace('T', ' ')}")
    changes = c.list_threshold_changes().get("items", [])
    if changes:
        st.markdown("**Change log**")
        st.dataframe(pd.DataFrame(changes)[["changed_at", "threshold_id", "old_warning_value", "new_warning_value",
                                            "old_critical_value", "new_critical_value", "changed_by", "reason"]],
                     hide_index=True, width="stretch")
