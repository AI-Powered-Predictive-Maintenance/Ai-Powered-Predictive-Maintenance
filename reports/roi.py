"""ROI / downtime cost-savings calculator (FR-REP-02).

Compares the cost of an unplanned failure with the cost of planned (predictive) maintenance.
Used by the Sensitivity Analysis page and inside the PDF report.
"""
from __future__ import annotations


def roi_breakdown(downtime_cost_per_hour: float, avoided_downtime_hours: float,
                  maintenance_cost: float, unplanned_repair_cost: float = 0.0,
                  failure_probability: float | None = None, currency: str = "USD") -> dict:
    """Return the cost-comparison table and savings.

    unplanned cost = downtime_cost_per_hour * avoided_downtime_hours + unplanned_repair_cost
    net savings    = unplanned cost - maintenance_cost
    ROI %          = net savings / maintenance_cost * 100

    If `failure_probability` is given, the expected (risk-weighted) savings are also returned:
    expected savings = failure_probability * unplanned cost - maintenance_cost.
    """
    values = {"downtime_cost_per_hour": downtime_cost_per_hour,
              "avoided_downtime_hours": avoided_downtime_hours,
              "maintenance_cost": maintenance_cost,
              "unplanned_repair_cost": unplanned_repair_cost}
    for name, value in values.items():
        if value is None or float(value) < 0:
            raise ValueError(f"{name} must be a non-negative number")
    if failure_probability is not None and not 0.0 <= float(failure_probability) <= 1.0:
        raise ValueError("failure_probability must be in [0, 1]")

    downtime_cost = float(downtime_cost_per_hour) * float(avoided_downtime_hours)
    unplanned = downtime_cost + float(unplanned_repair_cost)
    planned = float(maintenance_cost)
    net = unplanned - planned
    roi_pct = (net / planned * 100.0) if planned > 0 else None
    result = {
        "currency": currency,
        "downtime_cost": round(downtime_cost, 2),
        "unplanned_failure_cost": round(unplanned, 2),
        "planned_maintenance_cost": round(planned, 2),
        "net_savings": round(net, 2),
        "roi_percent": None if roi_pct is None else round(roi_pct, 1),
        "rows": [
            ("Lost production (downtime)", round(downtime_cost, 2), 0.0),
            ("Repair cost", round(float(unplanned_repair_cost), 2), round(planned, 2)),
            ("Total", round(unplanned, 2), round(planned, 2)),
        ],
    }
    if failure_probability is not None:
        result["failure_probability"] = float(failure_probability)
        result["expected_savings"] = round(float(failure_probability) * unplanned - planned, 2)
    return result
