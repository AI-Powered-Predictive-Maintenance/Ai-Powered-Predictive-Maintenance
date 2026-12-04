# Review fixes (December 2026)

Answers to the reviewer's comments. Every number below comes from a file in `evaluation/results/`.

| # | Review comment | What changed | Result | Files |
|---|---|---|---|---|
| 1 | Anomaly detection | Fixed by Youssef (commit 0c66112). We added a hard error if autoencoder features are missing (no silent 0.0), a logged warning on failure, an API test, and the anomaly score in local UI mode. | Validation PR-AUC 0.892, recall 0.815 at precision 0.80; test last cycle PR-AUC 0.880 | `app/model_service.py`, `src/anomaly.py`, `ui/local_backend.py`, `tests/test_api.py` |
| 2 | P(RUL<=30) not validated | Brier score, log loss, ECE and a reliability curve; the std behind the probability is rescaled by one factor k. | GRU Brier: test all cycles 0.0066 -> 0.0065, last cycle 0.0200 -> 0.0195 | `src/calibration.py`, `evaluation/calibrate_uncertainty.py`, `reliability_curve.png` |
| 3 | Intervals not calibrated (0.86 vs 0.90) | Conformal interval for the GRU, fitted on 5-fold cross-validated out-of-fold residuals of the 80 training engines. A fit on the 20 validation engines only was tried first and did not hold on test, so it was dropped. XGBoost keeps its quantile interval (already ~0.90). | GRU coverage: test all cycles 0.873 -> 0.909; last cycle 0.860 -> 0.870 (100 engines, SE ~0.03) | `evaluation/robustness_study.py` (part C), `artifacts/calibration.json` |
| 4 | SHAP/LIME explain XGBoost but RUL is from the GRU | Integrated Gradients on the GRU is now the default explanation (API and dashboard). SHAP/LIME stay as a labelled XGBoost view. | IG completeness gap reported per explanation | `xai/explainer.py`, `app/xai_service.py`, `app/ops.py` |
| 5 | GRU needs 59 cycles, 12 test engines unpredictable | Engines with 30-58 cycles use their full history; this reproduces the offline windows exactly (tested). Fewer than 30 cycles still returns 422. | All 100 test engines served | `src/serving.py`, `app/main.py`, `app/ops.py`, `tests/test_serving.py` |
| 6 | One seed, no tuning, validation used twice | Early stopping now uses 15 % of the training engines; validation is only for choosing. 3 seeds and a 4-setting GRU grid. | GRU test last-cycle RMSE 13.64 +/- 1.50 (3 seeds); grid prefers dropout 0.10 (val 10.43) | `evaluation/robustness_study.py`, `robustness_study.json` |
| 7 | S1 PDF had Gmail addresses and a WhatsApp link | Removed from the PDF text and link layer (redacted, not covered). | No emails or WhatsApp link left in any repo PDF | `HexaMind_S1_ProjectPlan_v2.pdf` |
| 8 | Proposal mentions vibration | 4 lines corrected to temperature / pressure / speed and rolling statistics. | - | `Proposal.pdf` |
| 9 | S3 IDs and text mismatch | S3 V3: same IDs, wording matches the code, traceability matrix uses real files and real tests, change log on page 1. | - | `HexaMind_S3_Requirements_v3.pdf` |
| 10 | S6 missing report chapters | S6 v2 adds Part B: abstract, introduction, data and method, results, discussion, limitations, conclusion, references. Latency now measured (GRU median 72 ms, p95 107 ms). | - | `HexaMind_S6_FinalReport_v2.pdf`, `latency_report.json` |

Tests: `pytest -q` -> 176 passed.

Reproduce:
```
python evaluation/robustness_study.py --parts C A B   # ~25 min on a 2-core CPU
python evaluation/calibrate_uncertainty.py            # report + reliability curve
python src/benchmark_latency.py --models xgboost gru --mc-samples 30 --runs 100 --out evaluation/results/latency_report.json
```

Known open points: one LSTM seed did not train (stuck at the mean; kept in the JSON, not averaged); anomaly recall 0.815 < 0.85; the production GRU was not retrained with the tuned dropout.
