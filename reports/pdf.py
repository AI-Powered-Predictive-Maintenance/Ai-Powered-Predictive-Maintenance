"""Diagnostic PDF report (FR-REP-01, FR-REP-02).

`collect_report_data(client, machine_id)` gathers everything through the API client
(remote FastAPI or local backend), `build_pdf(data)` renders it with ReportLab + Matplotlib.
The backend can expose the same output at GET /reports/machines/{machine_id} by calling
`build_pdf(collect_report_data(<backend service>, machine_id))`.

Sections: health summary, RUL trend with 90 % range, top SHAP drivers, alert history,
ROI / downtime cost comparison.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from reports.labels import (BAND_BLUE, SERIES_BLUE, SEVERITY_COLOR, SEVERITY_LABEL,  # noqa: E402
                            aggregate_by_sensor)
from reports.roi import roi_breakdown  # noqa: E402

DEFAULT_ROI = {"downtime_cost_per_hour": 5000.0, "avoided_downtime_hours": 48.0,
               "maintenance_cost": 15000.0, "unplanned_repair_cost": 60000.0}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"


# ---------------------------------------------------------------------- data
def _in_range(ts, start, end) -> bool:
    if ts is None:
        return True
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return (start is None or t >= start) and (end is None or t <= end)


def _utc(value, end_of_day: bool = False):
    if value is None:
        return None
    t = pd.Timestamp(value)
    if end_of_day and t == t.normalize():
        t = t + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def collect_report_data(client, machine_id, roi: dict | None = None, date_from=None, date_to=None) -> dict:
    """Gather the report content through the API client.

    `date_from` / `date_to` (date, datetime or ISO string; both optional) limit the RUL trend
    and the alert history, like GET /reports/machines/{id}?from&to.
    """
    from ui.api_client import fetch_all  # local import keeps reports/ free of UI imports at load

    start, end = _utc(date_from), _utc(date_to, end_of_day=True)
    filters = {"from": start.isoformat() if start is not None else None,
               "to": end.isoformat() if end is not None else None}
    detail = client.get_machine(machine_id)
    preds = [p for p in fetch_all(client.get_predictions, machine_id, **filters)
             if _in_range(p.get("predicted_at"), start, end)]
    alerts = [a for a in fetch_all(client.list_alerts, machine_id=machine_id, **filters)
              if _in_range(a.get("created_at"), start, end)]
    latest = detail.get("latest_prediction") or (preds[-1] if preds else {})
    explanation = None
    if latest.get("prediction_id") is not None:
        try:
            explanation = client.get_explanation(latest["prediction_id"], method="shap", top_k=0)
        except Exception:  # noqa: BLE001 - the report still renders without XAI
            explanation = None
    thresholds = client.list_thresholds().get("items", [])
    roi_inputs = dict(DEFAULT_ROI, **(roi or {}))
    if latest.get("failure_probability") is not None:
        roi_inputs.setdefault("failure_probability", latest["failure_probability"])
    return {
        "machine": detail.get("machine", {"machine_id": machine_id}),
        "latest": latest,
        "predictions": preds,
        "alerts": alerts,
        "explanation": explanation,
        "thresholds": thresholds,
        "roi_inputs": roi_inputs,
        "roi": roi_breakdown(**roi_inputs),
        "mode": getattr(client, "mode", "remote"),
        "period": (start, end),
        "generated_at": datetime.now(timezone.utc),
    }


# ---------------------------------------------------------------------- charts
def _rul_chart(preds: list[dict], thresholds: list[dict]) -> io.BytesIO:
    df = pd.DataFrame(preds)
    df["predicted_at"] = pd.to_datetime(df["predicted_at"], utc=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    ax.fill_between(df["predicted_at"], df["rul_low"], df["rul_high"], color=BAND_BLUE, alpha=0.55,
                    linewidth=0, label="90 % range")
    ax.plot(df["predicted_at"], df["rul"], color=SERIES_BLUE, linewidth=1.6, label="Predicted RUL")
    rul_t = next((t for t in thresholds if t.get("metric") == "rul"), None)
    if rul_t:
        for key, sev in (("warning_value", "warning"), ("critical_value", "critical")):
            ax.axhline(rul_t[key], color=SEVERITY_COLOR[sev], linewidth=1, linestyle="--")
            ax.text(df["predicted_at"].iloc[0], rul_t[key] + 2, f"{SEVERITY_LABEL[sev]} ≤ {rul_t[key]:.0f}",
                    fontsize=7, color=INK_2)
    ax.set_ylabel("RUL (cycles)", fontsize=8, color=INK_2)
    ax.set_ylim(0, 130)
    ax.tick_params(labelsize=7, colors=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _shap_chart(rows: list[dict]) -> io.BytesIO:
    rows = rows[:6][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 0.6), dpi=200)
    vals = [r["contribution"] for r in rows]
    cols = [SEVERITY_COLOR["critical"] if v < 0 else SERIES_BLUE for v in vals]
    ax.barh([r["description"] for r in rows], vals, color=cols, height=0.55)
    ax.axvline(0, color="#c2c2c2", linewidth=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.15 if v >= 0 else -0.15), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color=INK)
    ax.set_xlabel("Contribution to predicted RUL (cycles)  ·  negative = pushes toward failure",
                  fontsize=7, color=INK_2)
    ax.tick_params(labelsize=7, colors=INK_2)
    lim = max(abs(v) for v in vals) * 1.35 if vals else 1
    ax.set_xlim(-lim, lim)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------- pdf
def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=18, alignment=TA_LEFT,
                                textColor=colors.HexColor(INK), spaceAfter=2),
        "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor(INK_2)),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor(INK),
                             spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=9, leading=12),
        "small": ParagraphStyle("sm", parent=ss["Normal"], fontSize=7.5, leading=10,
                                textColor=colors.HexColor(INK_2)),
        "cell": ParagraphStyle("c", parent=ss["Normal"], fontSize=8, leading=10),
    }


def _table(data, widths, header=True):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK_2)),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#c2c2c2"))]
    t.setStyle(TableStyle(style))
    return t


def _money(v, cur="USD"):
    return f"{cur} {v:,.0f}"


def build_pdf(data: dict) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"HexaMind diagnostic report - {data['machine'].get('name', '')}")
    m, latest = data["machine"], data["latest"]
    name = m.get("name") or f"Machine {m.get('machine_id')}"
    sev = latest.get("severity") or "normal"
    start, end = data.get("period", (None, None))
    period = (f"{start:%Y-%m-%d} to {end:%Y-%m-%d}" if start is not None and end is not None
              else f"from {start:%Y-%m-%d}" if start is not None
              else f"up to {end:%Y-%m-%d}" if end is not None else "full history")
    story = [
        Paragraph("HexaMind · Machine Diagnostic Report", st["title"]),
        Paragraph(f"{name} (machine_id {m.get('machine_id')}) · generated "
                  f"{data['generated_at']:%Y-%m-%d %H:%M} UTC · data source: "
                  f"{'local models (FD001 test engines)' if data['mode'] == 'local' else 'HexaMind API'}"
                  f" · period: {period}",
                  st["sub"]),
        Spacer(1, 8),
    ]

    # 1. health summary
    anomaly = latest.get("anomaly_score")
    sev_cell = Paragraph(f'<font color="{SEVERITY_COLOR[sev]}">■</font> <b>{SEVERITY_LABEL[sev]}</b>', st["cell"])
    summary = [
        ["Severity", sev_cell, "Predicted RUL", f"{latest.get('rul', 0):.0f} cycles"],
        ["90 % RUL range", f"{latest.get('rul_low', 0):.0f} – {latest.get('rul_high', 0):.0f} cycles",
         "Failure probability (RUL ≤ 30)", f"{latest.get('failure_probability', 0):.0%}"],
        ["Anomaly score", "n/a (Autoencoder pending)" if anomaly is None else f"{anomaly:.2f}",
         "Model", latest.get("model_name", f"model {latest.get('model_id', '')}")],
        ["Last prediction", str(latest.get("predicted_at", ""))[:16].replace("T", " "),
         "Open alerts", str(sum(1 for a in data["alerts"] if a.get("status") != "closed"))],
    ]
    story += [Paragraph("1. Health summary", st["h2"]), _table(summary, [32 * mm, 50 * mm, 50 * mm, 46 * mm], header=False)]

    # 2. RUL trend
    story.append(Paragraph("2. RUL trend", st["h2"]))
    if not data["predictions"]:
        story.append(Paragraph("No predictions in the selected period.", st["body"]))
    else:
        story += [Image(_rul_chart(data["predictions"], data["thresholds"]), width=178 * mm, height=66 * mm),
                  Paragraph("Shaded band: 90 % prediction interval (Monte-Carlo dropout). "
                            "Dashed lines: current alert thresholds.", st["small"])]

    # 3. SHAP drivers
    story.append(Paragraph("3. Top contributing sensors (SHAP)", st["h2"]))
    exp = data.get("explanation")
    if exp and exp.get("contributions"):
        rows = aggregate_by_sensor(exp.get("all_contributions") or exp["contributions"])
        story.append(Image(_shap_chart(rows), width=178 * mm, height=(0.42 * min(len(rows), 6) + 0.6) * 25.4 * mm))
        tbl = [["Sensor", "Contribution (cycles)", "Effect"]]
        for r in rows[:3]:
            tbl.append([r["description"], f"{r['contribution']:+.2f}",
                        "lowers RUL (risk ↑)" if r["contribution"] < 0 else "raises RUL (risk ↓)"])
        story += [_table(tbl, [80 * mm, 40 * mm, 58 * mm]),
                  Paragraph(f"Explained model: {exp.get('explained_model', 'active model')}; base value "
                            f"{exp.get('base_value', 0):.1f} cycles. Feature-level values (rolling mean, "
                            "rolling std, EWMA) are summed per physical sensor.", st["small"])]
    else:
        story.append(Paragraph("No explanation available for the latest prediction.", st["body"]))

    # 4. alerts
    story.append(Paragraph("4. Alert history", st["h2"]))
    if data["alerts"]:
        tbl = [["Created", "Severity", "Status", "Message"]]
        for a in data["alerts"][:12]:
            tbl.append([str(a.get("created_at", ""))[:16].replace("T", " "),
                        SEVERITY_LABEL.get(a.get("severity"), a.get("severity")),
                        a.get("status", "new"), Paragraph(a.get("message", ""), st["cell"])])
        story.append(_table(tbl, [28 * mm, 18 * mm, 22 * mm, 110 * mm]))
    else:
        story.append(Paragraph("No alerts were raised for this machine in the selected period.", st["body"]))

    # 5. ROI
    roi, inp = data["roi"], data["roi_inputs"]
    cur = roi["currency"]
    tbl = [["Cost item", "Unplanned failure", "Planned maintenance"]]
    for label, unplanned, planned in roi["rows"]:
        tbl.append([label, _money(unplanned, cur), _money(planned, cur)])
    tbl.append(["Net savings", _money(roi["net_savings"], cur),
                "ROI " + (f"{roi['roi_percent']:.0f} %" if roi["roi_percent"] is not None else "n/a")])
    if "expected_savings" in roi:
        tbl.append(["Risk-weighted savings", _money(roi["expected_savings"], cur),
                    f"at failure probability {roi['failure_probability']:.0%}"])
    t = _table(tbl, [60 * mm, 55 * mm, 63 * mm])
    t.setStyle(TableStyle([("FONTNAME", (0, len(roi["rows"]) + 1), (-1, len(roi["rows"]) + 1), "Helvetica-Bold")]))
    story += [KeepTogether([
        Paragraph("5. ROI and downtime cost savings", st["h2"]), t,
        Paragraph(f"Assumptions (configurable): downtime cost {_money(inp['downtime_cost_per_hour'], cur)}/h, "
                  f"{inp['avoided_downtime_hours']:.0f} h of unplanned downtime avoided, planned maintenance "
                  f"{_money(inp['maintenance_cost'], cur)}, unplanned repair {_money(inp['unplanned_repair_cost'], cur)}.",
                  st["small"])])]

    story += [Spacer(1, 10), Paragraph(
        "HexaMind is a decision-support system: it never sends commands to machines. Predictions are "
        "estimates and must be confirmed by a qualified maintenance engineer.", st["small"])]

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor(INK_2))
        canvas.drawString(16 * mm, 8 * mm, f"HexaMind · {name}")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
