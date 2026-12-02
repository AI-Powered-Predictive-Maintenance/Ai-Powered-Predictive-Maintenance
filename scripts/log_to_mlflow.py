import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import tracking  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Log training and evaluation results to MLflow")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    parser.add_argument("--experiment", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "hexamind-rul"))
    parser.add_argument("--summary", default=str(ROOT / "models" / "training_summary.json"))
    parser.add_argument("--evaluation", default=str(ROOT / "evaluation" / "results" / "evaluation_metrics.csv"))
    args = parser.parse_args(argv)
    runs = tracking.log_training_summary(args.summary, args.tracking_uri, args.experiment)
    print(f"logged {runs} training runs")
    if Path(args.evaluation).is_file():
        rows = tracking.log_evaluation(args.evaluation, args.tracking_uri, args.experiment)
        print(f"logged {rows} evaluation rows")
    print(f"tracking uri: {args.tracking_uri}")


if __name__ == "__main__":
    main()
