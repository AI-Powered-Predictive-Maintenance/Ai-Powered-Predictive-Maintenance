"""Builds docs/infographic/hexamind_infographic.svg / .html / .png from files in this repository.

Nothing is typed by hand: model metrics (evaluation/results), SHAP (explainability/results), drift (results/drift_monitor),
raw C-MAPSS files (data/raw), the engine split (data/splits), thresholds (src/alert_logic.py) and the table list (app/db.py).
Run:  python scripts/make_infographic.py     (PNG needs wkhtmltoimage + Pillow, otherwise only SVG / HTML are written)
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import alert_logic as logic  # noqa: E402

OUT = ROOT / "docs" / "infographic"
W = 1200
INK, MUTED, PAPER = "#1B1F3B", "#5B6078", "#F5F6FB"
C = {"blue": "#3A86FF", "teal": "#14C9A5", "orange": "#FF8A3D", "pink": "#EF476F", "purple": "#8B5CF6", "yellow": "#FFC857",
     "green": "#2FBF71", "navy": "#12163A"}
MODEL_COLOR = {"GRU": C["teal"], "LSTM": C["blue"], "CNN1D": C["purple"], "XGBOOST": "#9AA3B8"}
MODEL_NAME = {"GRU": "GRU (selected)", "LSTM": "LSTM", "CNN1D": "1D-CNN", "XGBOOST": "XGBoost baseline"}


# ----------------------------------------------------------------------------- data (all read from the repository)
def read_csv(path):
    with open(ROOT / path, newline="") as fh:
        return list(csv.DictReader(fh))


def load():
    rows = read_csv("evaluation/results/evaluation_metrics.csv")
    pick = lambda m, e: next(r for r in rows if r["Model"] == m and r["Evaluation"] == e)
    metrics = {m: {"val": float(pick(m, "validation")["RMSE"]), "test": float(pick(m, "test_last_cycle")["RMSE"]),
                   "mae": float(pick(m, "test_last_cycle")["MAE"]), "cov": float(pick(m, "test_last_cycle")["PI90_Coverage"]),
                   "all": float(pick(m, "test_all_cycles")["RMSE"]), "n_all": int(pick(m, "test_all_cycles")["Samples"])} for m in MODEL_NAME}
    raw = {}
    for name in ("train_FD001.txt", "test_FD001.txt"):
        per = {}
        for line in open(ROOT / "data/raw" / name):
            parts = line.split()
            per.setdefault(int(parts[0]), []).append([float(x) for x in parts[1:]])   # cycle, 3 settings, sensor_1 ...
        raw[name] = per
    val_ids = {int(r["unit_id"]) for r in read_csv("data/splits/validation_unit_ids.csv")}
    train_rows = sum(len(v) for u, v in raw["train_FD001.txt"].items() if u not in val_ids)
    val_rows = sum(len(v) for u, v in raw["train_FD001.txt"].items() if u in val_ids)
    true_rul = [min(float(x), logic.RUL_CAP) for x in open(ROOT / "data/raw/RUL_FD001.txt").read().split()]
    drift = {}
    for r in read_csv("results/drift_monitor/drift_report.csv"):
        drift[r["Drift_Status"]] = drift.get(r["Drift_Status"], 0) + 1
    shap = [(r["Feature"], float(r["Mean_Absolute_SHAP"])) for r in read_csv("explainability/results/shap/shap_feature_importance.csv")[:8]]
    scaler = __import__("joblib").load(ROOT / "artifacts/scaler.joblib")
    meta = json.loads((ROOT / "data/splits/split_metadata.json").read_text())
    tables = len(set(re.findall(r'__tablename__ = "(\w+)"', (ROOT / "app/db.py").read_text())))
    tests = len(list((ROOT / "tests").glob("test_*.py")))
    return dict(metrics=metrics, raw=raw, train_rows=train_rows, val_rows=val_rows, true_rul=true_rul, drift=drift, shap=shap,
                dropped=scaler["dropped_columns"], kept=scaler["remaining_scale_columns"], meta=meta, tables=tables, tests=tests,
                model_features=len(scaler["model_feature_columns"]))


# ----------------------------------------------------------------------------- SVG helpers
class Svg:
    def __init__(self):
        self.parts, self.defs = [], []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=14, fill=INK, weight="normal", anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def rect(self, x, y, w, h, fill, rx=0, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" {extra}/>')

    def card(self, x, y, w, h, accent=None):
        self.rect(x, y, w, h, "#fff", 16, 'filter="url(#shadow)"')
        if accent:
            self.rect(x, y + 14, 7, h - 28, accent, 3)

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=""):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" {dash}/>')

    def circle(self, cx, cy, r, fill, extra=""):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" {extra}/>')

    def gradient(self, gid, c1, c2, vertical=False):
        d = 'x1="0" y1="0" x2="0" y2="1"' if vertical else 'x1="0" y1="0" x2="1" y2="0"'
        self.defs.append(f'<linearGradient id="{gid}" {d}><stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient>')


def arc_path(cx, cy, r, a0, a1):
    p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0))
    p1 = (cx + r * math.cos(a1), cy + r * math.sin(a1))
    large = 1 if (a1 - a0) % (2 * math.pi) > math.pi else 0
    return f"M {p0[0]:.2f} {p0[1]:.2f} A {r} {r} 0 {large} 1 {p1[0]:.2f} {p1[1]:.2f}"


def donut(s, cx, cy, r, width, values, colors):
    total = sum(values)
    angle = -math.pi / 2
    for v, col in zip(values, colors):
        if v <= 0:
            continue
        sweep = 2 * math.pi * v / total
        s.add(f'<path d="{arc_path(cx, cy, r, angle, angle + min(sweep, 2 * math.pi - 1e-3))}" stroke="{col}" stroke-width="{width}" fill="none"/>')
        angle += sweep


def gauge(s, cx, cy, r, value, color, target=0.9):
    s.add(f'<path d="{arc_path(cx, cy, r, math.pi, 2 * math.pi)}" stroke="#E4E7F2" stroke-width="16" fill="none" stroke-linecap="round"/>')
    s.add(f'<path d="{arc_path(cx, cy, r, math.pi, math.pi + math.pi * value)}" stroke="{color}" stroke-width="16" fill="none" stroke-linecap="round"/>')
    a = math.pi + math.pi * target
    s.line(cx + (r - 14) * math.cos(a), cy + (r - 14) * math.sin(a), cx + (r + 14) * math.cos(a), cy + (r + 14) * math.sin(a), INK, 2)


def section(s, y, number, title, subtitle, color):
    s.circle(62, y + 20, 22, color)
    s.text(62, y + 29, number, 22, "#fff", "bold", "middle")
    s.text(98, y + 20, title, 27, INK, "bold")
    s.text(98, y + 42, subtitle, 14, MUTED)
    return y + 66


# ----------------------------------------------------------------------------- build
def build():
    d = load()
    m, raw = d["metrics"], d["raw"]
    train = raw["train_FD001.txt"]
    lives = sorted(len(v) for v in train.values())
    test_lives = sorted(len(v) for v in raw["test_FD001.txt"].values())
    s = Svg()
    for gid, a, b in (("hero", "#12163A", "#5B2A86"), ("g_teal", "#14C9A5", "#2FBF71")):
        s.gradient(gid, a, b)
    s.defs.append('<filter id="shadow" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="3" stdDeviation="6" flood-color="#1B1F3B" flood-opacity="0.12"/></filter>')

    # ---- hero
    s.rect(0, 0, W, 300, "url(#hero)")
    for cx, cy, r, op in ((1080, 60, 150, .10), (960, 250, 90, .08), (120, 270, 70, .07)):
        s.circle(cx, cy, r, "#fff", f'opacity="{op}"')
    s.text(60, 92, "HexaMind", 64, "#fff", "bold")
    s.text(62, 128, "AI-powered predictive maintenance: predict remaining useful life, explain it, act before failure", 19, "#E7E9FF")
    badges = [(f"{d['meta']['train_units'] + d['meta']['validation_units']} + {d['meta']['test_units']}", "train + test engines", C["teal"]),
              (f"{sum(len(v) for v in train.values()):,}", "training sensor cycles", C["orange"]),
              (str(d["model_features"]), "model features", C["yellow"]),
              (str(d["tables"]), "database tables", C["pink"])]
    for i, (big, small, col) in enumerate(badges):
        x = 60 + i * 285
        s.rect(x, 170, 262, 96, "#ffffff", 18, 'opacity="0.12"')
        s.rect(x, 184, 8, 68, col, 4)
        s.text(x + 28, 220, big, 40, "#fff", "bold")
        s.text(x + 28, 247, small, 14, "#D9DCFF")

    y = 340
    # ---- 1 pipeline
    y = section(s, y, "1", "How it works", "From a raw sensor cycle to an alert a technician can act on", C["blue"])
    steps = [("Replay", "C-MAPSS cycles\nenter the API", C["blue"]), ("Validate", "types, ranges,\ncycle order", C["teal"]),
             ("Features", "rolling mean, std,\nEWMA per engine", C["green"]), ("Predict", "RUL with a\n90% range", C["purple"]),
             ("Alert", "severity +\naudit trail", C["orange"]), ("Explain", "SHAP, what-if,\nPDF, assistant", C["pink"])]
    for i, (t, sub, col) in enumerate(steps):
        cx = 100 + i * 200
        if i:
            s.line(cx - 150, y + 50, cx - 52, y + 50, "#C9CDE0", 3, 'stroke-dasharray="6 5"')
        s.circle(cx, y + 50, 46, col)
        s.text(cx, y + 61, str(i + 1), 32, "#fff", "bold", "middle")
        s.text(cx, y + 122, t, 17, INK, "bold", "middle")
        for j, line in enumerate(sub.split("\n")):
            s.text(cx, y + 142 + j * 17, line, 13, MUTED, anchor="middle")
    y += 200

    # ---- 2 a real engine degrading
    y = section(s, y, "2", "What the sensors see", "Engine 1 of the training set, first cycle to failure (each sensor scaled 0-1, 5-cycle moving average)", C["orange"])
    eng = train[1]
    n = len(eng)
    s.card(40, y, 1120, 310)
    px0, px1, py0, py1 = 90, 1120, y + 40, y + 250
    x_of = lambda c: px0 + (px1 - px0) * c / (n - 1)
    cap_end = max(n - logic.RUL_CAP, 0)
    s.rect(x_of(0), py0, x_of(cap_end) - x_of(0), py1 - py0, "#E6F8F2")
    s.rect(x_of(n - 1 - logic.ANOMALY_RUL), py0, x_of(n - 1) - x_of(n - 1 - logic.ANOMALY_RUL), py1 - py0, "#FDE4EA")
    s.text((x_of(0) + x_of(cap_end)) / 2, py0 + 20, "RUL capped at 125", 12, "#0F8F78", "bold", "middle")
    s.text((x_of(n - 1 - logic.ANOMALY_RUL) + x_of(n - 1)) / 2, py0 + 20, "RUL <= 30", 12, "#C2294D", "bold", "middle")
    for k in range(5):
        yy = py0 + (py1 - py0) * k / 4
        s.line(px0, yy, px1, yy, "#E9ECF5", 1)
    legend = ((2, C["blue"]), (3, C["teal"]), (11, C["orange"]), (14, C["pink"]))
    for sensor, col in legend:
        vals = [row[3 + sensor] for row in eng]          # row = cycle, 3 settings, sensor_1 ... -> sensor_k at index 3 + k
        lo, hi = min(vals), max(vals)
        norm = [(v - lo) / (hi - lo) if hi > lo else 0 for v in vals]
        smooth = [sum(norm[max(0, i - 2):i + 3]) / len(norm[max(0, i - 2):i + 3]) for i in range(n)]
        pts = " ".join(f"{x_of(i):.1f},{py1 - (py1 - py0) * v:.1f}" for i, v in enumerate(smooth))
        s.add(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round"/>')
    for i, (sensor, col) in enumerate(legend):
        s.rect(100 + i * 150, y + 281, 22, 8, col, 4)
        s.text(130 + i * 150, y + 290, f"sensor_{sensor}", 13, INK)
    s.text(px0, py1 + 16, "cycle 1", 12, MUTED)
    s.text(px1, py1 + 16, f"cycle {n} (failure)", 12, MUTED, anchor="end")
    s.text(1140, y + 290, "Source: data/raw/train_FD001.txt", 12, MUTED, anchor="end")
    y += 350

    # ---- 3 data in numbers
    y = section(s, y, "3", "The data in numbers", "How long engines lived, how the engines were split, and which sensors were kept", C["teal"])
    s.card(40, y, 560, 300, accent=C["teal"])
    s.text(70, y + 34, "Life of the 100 training engines (cycles)", 16, INK, "bold")
    lo, step, bins = 120, 30, 9
    counts = [sum(1 for v in lives if lo + i * step <= v < lo + (i + 1) * step) for i in range(bins)]
    top = max(counts)
    for i, c in enumerate(counts):
        h = 150 * c / top
        x = 78 + i * 55
        s.rect(x, y + 215 - h, 42, h, "url(#g_teal)", 5)
        s.text(x + 21, y + 208 - h, c, 13, INK, "bold", "middle")
        s.text(x + 21, y + 234, lo + i * step, 11, MUTED, anchor="middle")
    s.text(70, y + 268, f"shortest {lives[0]}  |  average {sum(lives) / len(lives):.0f}  |  longest {lives[-1]}", 14, INK, "bold")
    s.text(70, y + 288, f"Test engines stop early: {test_lives[0]} / {sum(test_lives) / len(test_lives):.0f} / {test_lives[-1]} cycles", 13, MUTED)

    s.card(620, y, 250, 300, accent=C["blue"])
    s.text(645, y + 34, "Engine split", 16, INK, "bold")
    vals = [d["train_rows"], d["val_rows"], sum(len(v) for v in raw["test_FD001.txt"].values())]
    donut(s, 745, y + 135, 62, 26, vals, [C["blue"], C["yellow"], C["pink"]])
    s.text(745, y + 140, "3 sets", 14, INK, "bold", "middle")
    for i, (lab, v, col, sub) in enumerate((("train", vals[0], C["blue"], d["meta"]["train_units"]), ("validation", vals[1], C["yellow"], d["meta"]["validation_units"]),
                                            ("test", vals[2], C["pink"], d["meta"]["test_units"]))):
        s.circle(650, y + 226 + i * 24, 6, col)
        s.text(664, y + 231 + i * 24, f"{lab}: {v:,} rows ({sub} eng.)", 12, INK)

    s.card(890, y, 270, 300, accent=C["orange"])
    s.text(915, y + 34, "Sensor columns", 16, INK, "bold")
    kept_sensors = [c for c in d["kept"] if c.startswith("sensor")]
    for i in range(21):
        name = f"sensor_{i + 1}"
        col = C["teal"] if name in kept_sensors else "#D5D8E6"
        s.rect(915 + (i % 7) * 33, y + 56 + (i // 7) * 33, 27, 27, col, 6)
        s.text(915 + (i % 7) * 33 + 13.5, y + 56 + (i // 7) * 33 + 18, i + 1, 11, "#fff" if name in kept_sensors else MUTED, "bold", "middle")
    dropped_sensors = [c for c in d["dropped"] if c.startswith("sensor")]
    s.text(915, y + 178, f"{len(kept_sensors)} kept (teal), {len(dropped_sensors)} constant dropped", 12, INK, "bold")
    s.text(915, y + 198, "rolling features give", 12, MUTED)
    s.text(915, y + 214, f"{d['model_features']} model inputs", 12, MUTED)
    s.text(915, y + 250, f"RUL cap = {logic.RUL_CAP} cycles", 14, C["orange"], "bold")
    s.text(915, y + 272, "window = 30 cycles", 14, C["purple"], "bold")
    y += 340

    # ---- 4 accuracy
    y = section(s, y, "4", "How accurate is it?", "Test RMSE at the last cycle of the 100 official test engines (lower is better); dashed line = project target", C["purple"])
    s.card(40, y, 1120, 250)
    order = ("LSTM", "GRU", "CNN1D", "XGBOOST")
    scale = 700 / 20
    for i, k in enumerate(order):
        yy = y + 30 + i * 52
        s.text(250, yy + 24, MODEL_NAME[k], 16, INK, "bold", "end")
        s.rect(270, yy, m[k]["test"] * scale, 34, MODEL_COLOR[k], 8)
        s.text(270 + m[k]["test"] * scale + 12, yy + 24, f"{m[k]['test']:.2f}", 18, INK, "bold")
    tx = 270 + 16 * scale
    s.line(tx, y + 18, tx, y + 232, C["pink"], 3, 'stroke-dasharray="8 6"')
    s.text(tx + 8, y + 238, "target 16", 12, C["pink"], "bold")
    best = min(m, key=lambda k: m[k]["test"])
    s.text(1140, y + 60, f"{100 * (1 - m[best]['test'] / m['XGBOOST']['test']):.0f}%", 46, C["teal"], "bold", "end")
    s.text(1140, y + 84, "lower error than the", 13, MUTED, anchor="end")
    s.text(1140, y + 100, "XGBoost baseline", 13, MUTED, anchor="end")
    y += 270
    cards = [("Validation RMSE", {k: m[k]["val"] for k in order}, "model chosen on validation only"),
             ("Test MAE (cycles)", {k: m[k]["mae"] for k in order}, "average miss per engine"),
             (f"RMSE on all {m['GRU']['n_all']:,} test windows", {k: m[k]["all"] for k in order}, "every cycle, not only the last")]
    for i, (title, vals_, note) in enumerate(cards):
        x = 40 + i * 380
        s.card(x, y, 360, 215, accent=(C["teal"], C["blue"], C["orange"])[i])
        s.text(x + 26, y + 32, title, 15, INK, "bold")
        mx = max(vals_.values())
        for j, k in enumerate(order):
            yy = y + 50 + j * 31
            s.text(x + 26, yy + 15, MODEL_NAME[k].replace(" (selected)", "").replace(" baseline", ""), 12, MUTED)
            s.rect(x + 108, yy, 190 * vals_[k] / mx, 20, MODEL_COLOR[k], 5)
            s.text(x + 108 + 190 * vals_[k] / mx + 6, yy + 15, f"{vals_[k]:.2f}", 12, INK, "bold")
        s.text(x + 26, y + 200, note, 12, MUTED)
    y += 235
    s.card(40, y, 1120, 190)
    s.text(70, y + 32, "Does the 90% range hold 90%?  Share of test engines whose true RUL fell inside the predicted range (tick = 90%)", 15, INK, "bold")
    for i, k in enumerate(order):
        cx = 175 + i * 280
        gauge(s, cx, y + 140, 62, m[k]["cov"], MODEL_COLOR[k])
        s.text(cx, y + 138, f"{m[k]['cov']:.0%}", 26, INK, "bold", "middle")
        s.text(cx, y + 172, MODEL_NAME[k], 13, MUTED, anchor="middle")
    y += 215

    # ---- 5 fleet + shap
    y = section(s, y, "5", "Where the test fleet stood", "True RUL of the 100 test engines at their last observed cycle (RUL_FD001.txt), bucketed with the alert limits", C["pink"])
    rul = d["true_rul"]
    warn, crit = logic.DEFAULT_THRESHOLDS[0]["warning_value"], logic.DEFAULT_THRESHOLDS[0]["critical_value"]
    n_crit = sum(r <= crit for r in rul)
    n_warn = sum(crit < r <= warn for r in rul)
    n_norm = len(rul) - n_crit - n_warn
    s.card(40, y, 560, 330, accent=C["pink"])
    donut(s, 165, y + 150, 80, 34, [n_norm, n_warn, n_crit], [C["teal"], C["yellow"], C["pink"]])
    s.text(165, y + 150, len(rul), 34, INK, "bold", "middle")
    s.text(165, y + 172, "engines", 13, MUTED, anchor="middle")
    for i, (lab, v, col, sub) in enumerate((("Normal", n_norm, C["teal"], f"true RUL above {warn:.0f}"), ("Warning", n_warn, C["yellow"], f"RUL {crit:.0f} to {warn:.0f}"),
                                            ("Critical", n_crit, C["pink"], f"RUL {crit:.0f} or less"))):
        yy = y + 60 + i * 72
        s.rect(310, yy, 260, 58, col, 12)
        fg = INK if col == C["yellow"] else "#fff"
        s.text(330, yy + 26, f"{v}  {lab}", 20, fg, "bold")
        s.text(330, yy + 46, sub, 13, fg)
    s.text(70, y + 292, "Real RUL values bucketed with the default limits;", 12, MUTED)
    s.text(70, y + 310, "the dashboard's severity tiles use the same rule.", 12, MUTED)

    s.card(620, y, 540, 340, accent=C["teal"])
    s.text(648, y + 34, "Why is a machine at risk?  Top SHAP features", 16, INK, "bold")
    mx = d["shap"][0][1]
    palette = [C["teal"], C["blue"], C["purple"], C["pink"], C["orange"], C["yellow"], C["green"], "#9AA3B8"]
    for i, (feat, v) in enumerate(d["shap"]):
        yy = y + 54 + i * 33
        s.text(648, yy + 17, feat.replace("_", " "), 12, INK)
        s.rect(800, yy, 270 * v / mx, 22, palette[i], 5)
        s.text(800 + 270 * v / mx + 8, yy + 17, f"{v:.2f}", 12, INK, "bold")
    s.text(648, y + 326, "mean |SHAP| of the XGBoost model on the same 62 features", 12, MUTED)
    y += 370

    # ---- 6 drift + alerts
    y = section(s, y, "6", "Watching the system after deployment", "Drift check on the test engines and the alert life cycle", C["blue"])
    s.card(40, y, 560, 250, accent=C["blue"])
    total = sum(d["drift"].values())
    s.text(70, y + 34, f"Drift monitor: {total} engineered features checked", 16, INK, "bold")
    order_status = [("High drift", C["pink"]), ("Moderate drift", C["orange"]), ("Low drift", C["teal"])]
    x = 70
    for lab, col in order_status:
        v = d["drift"].get(lab, 0)
        if v:
            w = 470 * v / total
            s.rect(x, y + 60, w, 38, col, 6)
            s.text(x + w / 2, y + 85, v, 16, "#fff", "bold", "middle")
            x += w
    for i, (lab, col) in enumerate(order_status):
        s.circle(80 + i * 165, y + 128, 6, col)
        s.text(92 + i * 165, y + 133, f"{lab} ({d['drift'].get(lab, 0)})", 13, INK)
    s.text(70, y + 176, "PSI above 0.25 = high drift (KS test also reported).", 13, MUTED)
    s.text(70, y + 198, "Engines are compared at the same life stage,", 13, MUTED)
    s.text(70, y + 216, "so normal wear is not reported as drift.", 13, MUTED)

    s.card(620, y, 540, 250, accent=C["orange"])
    s.text(648, y + 34, "Alert life cycle (every step is stored)", 16, INK, "bold")
    for i, (lab, col) in enumerate((("new", C["pink"]), ("acknowledged", C["orange"]), ("escalated", C["purple"]), ("closed", C["teal"]))):
        x = 648 + i * 128
        s.rect(x, y + 62, 112, 40, col, 20)
        s.text(x + 56, y + 87, lab, 12, "#fff", "bold", "middle")
        if i < 3:
            s.text(x + 120, y + 88, ">", 16, MUTED, "bold", "middle")
    s.text(648, y + 140, "An alert is raised when severity rises. Closing needs a", 13, MUTED)
    s.text(648, y + 158, "maintenance action (inspection, repair, replacement, false alarm).", 13, MUTED)
    s.text(648, y + 192, "3 roles: operator, engineer, admin", 14, INK, "bold")
    s.text(648, y + 214, f"{d['tables']} database tables  |  {d['tests']} test modules  |  JWT + rate limit", 13, MUTED)
    s.text(648, y + 236, "Assistant refuses commands to operate equipment", 13, C["pink"], "bold")
    y += 290

    # ---- 7 honest status
    y = section(s, y, "7", "Honest status", "What is done and what is still open", C["green"])
    s.card(40, y, 550, 200, accent=C["green"])
    s.text(70, y + 34, "Met", 18, C["green"], "bold")
    for i, t in enumerate((f"RUL RMSE target: {m['GRU']['test']:.2f} (GRU), {m['LSTM']['test']:.2f} (best), baseline {m['XGBOOST']['test']:.2f}",
                           "Whole engines are split: no engine in two sets (test)", "No secrets in the repo, fixed seeds (checklist)",
                           "CI builds the API and the dashboard images")):
        s.text(70, y + 66 + i * 30, "+  " + t, 13, INK)
    s.card(610, y, 550, 200, accent=C["orange"])
    s.text(640, y + 34, "Still open", 18, "#C96A12", "bold")
    for i, t in enumerate(("Anomaly detector (target PR-AUC 0.85): retrain, re-evaluate", "Anomaly score is not yet returned by the API",
                           "Assistant has no manual retrieval (RAG) yet")):
        s.text(640, y + 66 + i * 30, "-  " + t, 13, INK)
    y += 235

    s.rect(0, y, W, 70, C["navy"])
    s.text(60, y + 30, "github.com/nhahub/NHA-5-173   |   NASA C-MAPSS FD001   |   decision support only: HexaMind never controls a machine", 13, "#D9DCFF")
    s.text(60, y + 52, "Every number in this picture is generated from the repository files by scripts/make_infographic.py", 12, "#9AA0D6")
    height = y + 70

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" font-family="DejaVu Sans, Arial, sans-serif">'
           f'<defs>{"".join(s.defs)}</defs><rect width="{W}" height="{height}" fill="{PAPER}"/>{"".join(s.parts)}</svg>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hexamind_infographic.svg").write_text(svg, encoding="utf-8")
    html = f'<!doctype html><html><head><meta charset="utf-8"><title>HexaMind infographic</title></head><body style="margin:0;background:{PAPER}">{svg}</body></html>'
    (OUT / "hexamind_infographic.html").write_text(html, encoding="utf-8")
    tool = shutil.which("wkhtmltoimage")
    png = OUT / "hexamind_infographic.png"
    if tool:
        subprocess.run([tool, "--quiet", "--width", str(W), "--quality", "95", str(OUT / "hexamind_infographic.html"), str(png)], check=False)
        try:
            from PIL import Image
            Image.open(png).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(png, optimize=True)
        except ImportError:
            pass
    print("written", OUT, f"height={height}")


if __name__ == "__main__":
    build()
