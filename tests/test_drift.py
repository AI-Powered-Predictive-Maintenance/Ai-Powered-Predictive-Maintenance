import pytest

from drift_monitor import check_drift
from helpers import make_processed


def test_check_drift_accepts_dataframes_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = make_processed(seed=1)
    recent = reference.copy()

    result = check_drift(recent, reference, min_rows_per_stage=10)

    assert {"Feature", "PSI", "KS_Statistic", "Drift_Status"} <= set(result.columns)
    assert result["Drift_Status"].eq("Low drift").all()   # identical data: no drift
    assert "stage_report" in result.attrs
    assert list(tmp_path.iterdir()) == []


def test_shifted_data_is_flagged_high(tmp_path):
    reference = make_processed(seed=1)
    recent = make_processed(seed=2, shift=5.0)

    result = check_drift(recent, reference, min_rows_per_stage=10, output_dir=tmp_path)

    assert result["Drift_Status"].eq("High drift").any()
    assert (tmp_path / "drift_report.csv").exists()
    assert (tmp_path / "drift_stage_report.csv").exists()
    assert (tmp_path / "drift_top_features.png").exists()


def test_too_little_data_raises():
    reference = make_processed(n_units=1, n_cycles=40)
    recent = make_processed(n_units=1, n_cycles=40, seed=3)

    with pytest.raises(RuntimeError):
        check_drift(recent, reference, min_rows_per_stage=1000)
