import json

import pytest

from src import report as report_module


@pytest.fixture
def tmp_report(tmp_path, monkeypatch):
    monkeypatch.setattr(report_module, "EVALUATION_DIR", tmp_path)
    monkeypatch.setattr(report_module, "REPORT_PATH", tmp_path / "evaluation_report.json")
    monkeypatch.setattr(report_module, "CSV_PATH", tmp_path / "evaluation_metrics.csv")
    return tmp_path


def _rul_model():
    split = {"RMSE": 1.0, "MAE": 0.5, "PI90_Coverage": 0.9, "PI90_Mean_Width": 10.0, "Samples": 5}
    return {
        "validation": split, "test_all_cycles": split, "test_last_cycle": split,
        "latency": {"latency_ms_median": 1.2, "latency_ms_p95": 2.0, "repeats": 50},
    }


def _autoencoder():
    split = {"PR_AUC": 0.5, "ROC_AUC": 0.7, "Precision": 0.8, "Recall": 0.3,
             "Threshold": 0.16, "Positive_Rate": 0.15, "Samples": 10}
    return {
        "validation": split, "test_all_cycles": split, "test_last_cycle": split,
        "latency": {"latency_ms_median": 0.2, "latency_ms_p95": 0.4, "repeats": 50},
    }


def test_csv_has_latency_and_anomaly_rows(tmp_report):
    rep = {"_meta": {"mc_dropout_seed": 42}, "xgboost": _rul_model(), "autoencoder": _autoencoder()}
    report_module.save_report(rep)
    frame = report_module.write_csv(rep)

    assert {"XGBOOST", "AUTOENCODER"} == set(frame["Model"])
    assert (frame["Evaluation"] == "latency").sum() == 2
    assert frame.loc[frame["Model"] == "AUTOENCODER", "PR_AUC"].notna().any()
    assert "_META" not in set(frame["Model"])


def test_load_report_roundtrip_and_missing(tmp_report):
    assert report_module.load_report() == {}
    report_module.save_report({"a": 1})
    assert json.loads((tmp_report / "evaluation_report.json").read_text()) == {"a": 1}
