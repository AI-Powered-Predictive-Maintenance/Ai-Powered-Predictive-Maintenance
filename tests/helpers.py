import numpy as np
import pandas as pd

SENSORS = [f"sensor_{i}" for i in (2, 3, 4)]


def make_processed(n_units=6, n_cycles=80, shift=0.0, seed=0):
    """Small synthetic frame with the processed-CSV layout (unit_id, cycle, settings, sensors, RUL)."""
    rng = np.random.default_rng(seed)
    rows = []

    for unit in range(1, n_units + 1):
        for cycle in range(1, n_cycles + 1):
            row = {"unit_id": unit, "cycle": cycle, "setting_1": 0.0, "setting_2": 0.0}
            for sensor in SENSORS:
                row[sensor] = rng.normal(shift, 1.0) + 0.01 * cycle
            row["RUL"] = min(125, n_cycles - cycle)
            rows.append(row)

    return pd.DataFrame(rows)
