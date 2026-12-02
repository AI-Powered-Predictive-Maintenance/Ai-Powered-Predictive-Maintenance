"""Leakage tests (Stage 4 section 5, risk R-07): engines never cross splits, scaler and RUL cap use training data only.

Works on the real FD001 files in data/raw/, no generated data needed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import preprocessing as pre  # noqa: E402


def test_validation_engines_never_appear_in_training():
    train, validation = pre.split_data(pre.calculate_train_rul(pre.load_data()[0]))
    assert set(train.unit_id).isdisjoint(set(validation.unit_id))
    assert train.unit_id.nunique() == 80 and validation.unit_id.nunique() == 20


def test_split_is_reproducible_and_matches_the_committed_ids():
    first = pre.split_data(pre.calculate_train_rul(pre.load_data()[0]))
    second = pre.split_data(pre.calculate_train_rul(pre.load_data()[0]))
    assert sorted(first[1].unit_id.unique()) == sorted(second[1].unit_id.unique())
    committed = pd.read_csv(ROOT / "data" / "splits" / "validation_unit_ids.csv").unit_id.tolist()
    assert sorted(first[1].unit_id.unique().tolist()) == sorted(committed)


def test_whole_engines_are_kept_together():
    raw = pre.calculate_train_rul(pre.load_data()[0])
    train, validation = pre.split_data(raw)
    lengths = raw.groupby("unit_id").size()
    assert train.groupby("unit_id").size().equals(lengths[train.unit_id.unique()].reindex(train.groupby("unit_id").size().index))
    assert len(train) + len(validation) == len(raw)


def test_training_rul_is_capped_and_ends_at_zero():
    raw = pre.calculate_train_rul(pre.load_data()[0])
    assert raw.RUL.max() == pre.RUL_CAP == 125
    assert (raw.groupby("unit_id").RUL.min() == 0).all()
    assert (raw.groupby("unit_id").RUL.apply(lambda s: s.is_monotonic_decreasing)).all()


def test_test_labels_come_from_rul_file_and_are_capped():
    train_raw, test_raw, rul = pre.load_data()
    test = pre.calculate_test_rul(test_raw, rul)
    last = test.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1).sort_values("unit_id")
    assert np.allclose(last.RUL.to_numpy(), np.minimum(rul["RUL"].to_numpy(), 125))


def test_scaler_is_fitted_on_training_engines_only():
    train_raw, test_raw, rul = pre.load_data()
    train, validation = pre.split_data(pre.calculate_train_rul(train_raw))
    test = pre.calculate_test_rul(test_raw, rul)
    train, validation, test, dropped, remaining, _ = pre.remove_constant_sensors(train, validation, test)
    *_, scaler = pre.normalize_data(train, validation, test, remaining)
    assert np.allclose(scaler.data_min_, train[remaining].min().to_numpy())
    assert np.allclose(scaler.data_max_, train[remaining].max().to_numpy())
    # the scaler's range is exactly the training range: validation / test rows did not influence it
    assert (train[remaining].to_numpy() >= scaler.data_min_ - 1e-9).all()


def test_committed_scaler_matches_the_pipeline():
    stored = joblib.load(ROOT / "artifacts" / "scaler.joblib")
    scaler = stored["scaler"] if isinstance(stored, dict) else stored
    train_raw, test_raw, rul = pre.load_data()
    train, validation = pre.split_data(pre.calculate_train_rul(train_raw))
    test = pre.calculate_test_rul(test_raw, rul)
    train, validation, test, dropped, remaining, _ = pre.remove_constant_sensors(train, validation, test)
    assert np.allclose(scaler.data_min_, train[remaining].min().to_numpy())
