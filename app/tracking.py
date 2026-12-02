import logging

log = logging.getLogger("hexamind.tracking")


def _mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError:
        return None


def configure(settings):
    if not settings.mlflow_tracking_uri:
        return None
    mlflow = _mlflow()
    if mlflow is None:
        log.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed")
        return None
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    return mlflow


def log_prediction(settings, model_name, window_size, result, latency_ms):
    if not (settings.mlflow_tracking_uri and settings.log_predictions_to_mlflow):
        return
    try:
        mlflow = configure(settings)
        if mlflow is None:
            return
        with mlflow.start_run(run_name=f"serve-{model_name}", nested=False):
            mlflow.log_params({"model": model_name, "window_size": window_size})
            mlflow.log_metrics({"rul_mean": result["rul_mean"], "latency_ms": latency_ms})
    except Exception as exc:
        log.warning("MLflow logging skipped: %s", exc)


def log_training_summary(summary_path, tracking_uri=None, experiment="hexamind-rul"):
    import json
    from pathlib import Path

    mlflow = _mlflow()
    if mlflow is None:
        raise RuntimeError("mlflow is not installed; pip install -r requirements-api.txt")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    best = summary.get("best_model_by_val_rmse")
    for run in summary["runs"]:
        with mlflow.start_run(run_name=run["model"]):
            params = {k: v for k, v in run.get("hyperparameters", {}).items()}
            params.update({"rul_cap": summary.get("rul_cap"), "window_size": summary.get("window_size"),
                           "num_features": summary.get("num_features"), "selected_by_val": run["model"] == best})
            mlflow.log_params(params)
            for split in ("validation", "test_all_cycles", "test_last_cycle"):
                for key, value in run.get(split, {}).items():
                    mlflow.log_metric(f"{split}_{key}", float(value))
            if "cv_rmse_mean" in run:
                mlflow.log_metric("cv_rmse_mean", float(run["cv_rmse_mean"]))
                mlflow.log_metric("cv_rmse_std", float(run["cv_rmse_std"]))
            artifact = Path(summary_path).resolve().parent.parent / run["artifact"]
            if artifact.is_file():
                mlflow.log_artifact(str(artifact), artifact_path="model")
    return len(summary["runs"])


def log_evaluation(csv_path, tracking_uri=None, experiment="hexamind-rul"):
    import pandas as pd

    mlflow = _mlflow()
    if mlflow is None:
        raise RuntimeError("mlflow is not installed; pip install -r requirements-api.txt")
    frame = pd.read_csv(csv_path)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    for model, rows in frame.groupby("Model"):
        with mlflow.start_run(run_name=f"eval-{str(model).lower()}"):
            mlflow.log_param("model", str(model).lower())
            for _, row in rows.iterrows():
                prefix = str(row["Evaluation"])
                for column in ("RMSE", "MAE", "PI90_Coverage", "PI90_Mean_Width", "Samples"):
                    mlflow.log_metric(f"{prefix}_{column.lower()}", float(row[column]))
    return len(frame)
