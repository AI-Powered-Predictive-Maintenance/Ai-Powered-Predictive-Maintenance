# Legacy autoencoder run (do not cite as final)

Produced by an older version of the training script: rolling window 5, a private StandardScaler, 51 features
(`config.json`: `rolling_window`, `input_dim`). The current code (`anomaly_detection/train_autoencoder.py`) uses the
project scaler and `src/features.py` with a 30-cycle window and writes to `results/autoencoder/`, so these files
are not comparable with the current pipeline and the evaluation scripts cannot read them.

Reported PR-AUC of this run on the test engines: 0.549 (target 0.85, not met).

Regenerate the current results:

    python anomaly_detection/train_autoencoder.py --feature_set engineered
    python anomaly_detection/evaluate_ae_validation.py
    python anomaly_detection/evaluate_autoencoder.py
    python evaluation/evaluation.py
