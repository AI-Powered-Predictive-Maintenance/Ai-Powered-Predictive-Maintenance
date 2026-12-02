"""Shared display helpers: sensor names, severity colours, SHAP aggregation."""
from __future__ import annotations

SENSOR_INFO = {
    "setting_1": ("Op. setting 1", "altitude", ""),
    "setting_2": ("Op. setting 2", "Mach number", ""),
    "sensor_2": ("T24", "LPC outlet temperature", "°R"),
    "sensor_3": ("T30", "HPC outlet temperature", "°R"),
    "sensor_4": ("T50", "LPT outlet temperature", "°R"),
    "sensor_6": ("P15", "Bypass-duct pressure", "psia"),
    "sensor_7": ("P30", "HPC outlet pressure", "psia"),
    "sensor_8": ("Nf", "Physical fan speed", "rpm"),
    "sensor_9": ("Nc", "Physical core speed", "rpm"),
    "sensor_11": ("Ps30", "HPC outlet static pressure", "psia"),
    "sensor_12": ("phi", "Fuel flow / Ps30", "pps/psi"),
    "sensor_13": ("NRf", "Corrected fan speed", "rpm"),
    "sensor_14": ("NRc", "Corrected core speed", "rpm"),
    "sensor_15": ("BPR", "Bypass ratio", ""),
    "sensor_17": ("htBleed", "Bleed enthalpy", ""),
    "sensor_20": ("W31", "HPT coolant bleed", "lbm/s"),
    "sensor_21": ("W32", "LPT coolant bleed", "lbm/s"),
}

# Status palette (good / warning / critical) - always paired with a text label.
SEVERITY_COLOR = {"normal": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d", "unknown": "#9e9e9e"}
SEVERITY_LABEL = {"normal": "Normal", "warning": "Warning", "critical": "Critical", "unknown": "No prediction"}
SEVERITY_ICON = {"normal": "●", "warning": "▲", "critical": "■", "unknown": "○"}
SERIES_BLUE = "#257de0"
BAND_BLUE = "#9dc8f7"


def sensor_label(channel: str, long: bool = False) -> str:
    short, desc, unit = SENSOR_INFO.get(channel, (channel, channel, ""))
    if not long:
        return f"{short} ({channel.replace('sensor_', 's')})" if channel.startswith("sensor_") else short
    return f"{short} – {desc}" + (f" [{unit}]" if unit else "")


def base_channel(feature: str) -> str:
    """sensor_11_rolling_mean -> sensor_11; setting_1 -> setting_1."""
    for suffix in ("_rolling_mean", "_rolling_std", "_ewma"):
        if feature.endswith(suffix):
            return feature[: -len(suffix)]
    return feature


def aggregate_by_sensor(contributions: list[dict]) -> list[dict]:
    """Sum feature-level SHAP values per physical sensor, sorted by |impact|.

    Negative values lower the predicted RUL (push toward failure).
    """
    totals: dict[str, float] = {}
    parts: dict[str, list[str]] = {}
    for c in contributions:
        ch = base_channel(c["feature"])
        totals[ch] = totals.get(ch, 0.0) + float(c["contribution"])
        parts.setdefault(ch, []).append(c["feature"])
    rows = [{"sensor": ch, "label": sensor_label(ch), "description": sensor_label(ch, long=True),
             "contribution": round(v, 3), "features": parts[ch]} for ch, v in totals.items()]
    return sorted(rows, key=lambda r: abs(r["contribution"]), reverse=True)
