"""Додає результати analyze_metrics.py до вже створеного MLflow Run (ЛР4).

Run ID береться з run_metadata.json, який записує train_yolo.py,
тому копіювати ідентифікатор вручну не потрібно.

Приклад:
    python scripts/analyze_metrics.py \
        --results runs/detect/lab04_script/yolo11n_mlflow_exp01/results.csv \
        --output-dir runs/detect/lab04_script/yolo11n_mlflow_exp01/analysis
    python scripts/log_analysis_to_mlflow.py \
        --run-dir runs/detect/lab04_script/yolo11n_mlflow_exp01
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import os

from mlflow.tracking import MlflowClient


def parse_args():
    parser = ArgumentParser(description="Log analyze_metrics.py results to an existing MLflow run")
    parser.add_argument("--run-dir", type=str, required=True, help="YOLO run directory (with run_metadata.json)")
    parser.add_argument("--analysis-dir", type=str, default=None,
                        help="Directory with analysis results (default: <run-dir>/analysis)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="MLflow Run ID (default: mlflow_run_id from run_metadata.json)")
    parser.add_argument("--tracking-uri", type=str, default=None,
                        help="MLflow Tracking Server URI (default: from run_metadata.json or $MLFLOW_TRACKING_URI)")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    analysis_dir = Path(args.analysis_dir) if args.analysis_dir else run_dir / "analysis"
    if not analysis_dir.is_dir():
        raise FileNotFoundError(f"Analysis directory not found: {analysis_dir}. Run analyze_metrics.py first")

    metadata_path = run_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    run_id = args.run_id or metadata.get("mlflow_run_id")
    if not run_id:
        raise SystemExit("MLflow Run ID not found: pass --run-id or train with the LR4 train_yolo.py")
    tracking_uri = (args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
                    or metadata.get("mlflow_tracking_uri", "http://127.0.0.1:5000"))

    # MlflowClient дописує файли до завершеного Run, не змінюючи його статус і час завершення
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    client.log_artifacts(run_id, str(analysis_dir), artifact_path="analysis")
    client.set_tag(run_id, "analysis.completed", "true")

    print(f"Run: {run.info.run_name} ({run_id})")
    print(f"Logged {len(list(analysis_dir.iterdir()))} files from {analysis_dir} to artifacts/analysis")


if __name__ == "__main__":
    main()
