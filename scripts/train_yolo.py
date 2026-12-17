"""Автоматизований запуск навчання YOLO з реєстрацією в MLflow (ЛР4).

Скрипт з ЛР3 + MLflow: параметри, теги, метрики за епохами та артефакти
передаються на MLflow Tracking Server (адреса з MLFLOW_TRACKING_URI).

Приклад:
    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python scripts/train_yolo.py --epochs 20 --imgsz 416 --batch 8 --device cpu \
        --name yolo11n_mlflow_exp01
"""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import json
import math
import os
import platform
import subprocess
import sys
import time

import mlflow
import pandas as pd
import torch
import ultralytics
import yaml
from ultralytics import YOLO, settings

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"

# Основні метрики якості: назва в MLflow -> початок назви колонки в results.csv
METRIC_PREFIXES = {
    "precision": "metrics/precision",
    "recall": "metrics/recall",
    "mAP50": "metrics/mAP50(",
    "mAP50_95": "metrics/mAP50-95",
}
# Втрати: у MLflow зберігаємо під тими самими назвами, що й у results.csv
LOSS_COLUMNS = [
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
]


def parse_args():
    parser = ArgumentParser(
        description="Automated YOLO training for Construction-PPE-small dataset with MLflow tracking"
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="Base YOLO model or path to model weights")
    parser.add_argument("--data", type=str, default="datasets/construction-ppe-small/data.yaml",
                        help="Path to dataset YAML configuration")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Training device: cpu or GPU index, for example 0")
    # Ultralytics 8.4 кладе відносний project у runs/detect/
    parser.add_argument("--project", type=str, default="lab04_script",
                        help="Directory for experiment results (relative -> runs/detect/<project>)")
    parser.add_argument("--name", type=str, default=None,
                        help="Experiment name. If not specified, a timestamp-based name is used")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--experiment", type=str, default="Construction-PPE-YOLO-Automated",
                        help="MLflow experiment name")
    parser.add_argument("--tracking-uri", type=str, default=None,
                        help="MLflow Tracking Server URI (default: $MLFLOW_TRACKING_URI)")
    return parser.parse_args()


def create_experiment_name(model_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_model_name = Path(model_name).stem
    return f"{clean_model_name}_construction_ppe_{timestamp}"


def save_run_metadata(run_dir: Path, args, extra: dict | None = None) -> None:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "mlflow_version": mlflow.__version__,
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "run_dir": str(run_dir),
        "best_model_path": str(run_dir / "weights" / "best.pt"),
        "last_model_path": str(run_dir / "weights" / "last.pt"),
    }
    metadata.update(extra or {})
    output_path = run_dir / "run_metadata.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)


# ------------------------------------------------------------------ Git / DVC
def git(*cmd) -> str:
    result = subprocess.run(["git", *cmd], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def get_git_commit() -> str:
    return git("rev-parse", "HEAD")


def get_git_dirty() -> str:
    result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    if result.returncode != 0:
        return "unknown"
    return str(bool(result.stdout.strip())).lower()


def get_dvc_md5(data_yaml: Path) -> str:
    """Хеш версії датасету з .dvc-файлу (datasets/<name>.dvc), тобто точна версія даних."""
    dvc_file = data_yaml.parent.with_suffix(".dvc")
    if not dvc_file.is_file():
        return "unknown"
    meta = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    try:
        return str(meta["outs"][0]["md5"])
    except (KeyError, IndexError, TypeError):
        return "unknown"


# ------------------------------------------------------------------ MLflow
def check_server(tracking_uri: str) -> None:
    """Зрозуміла помилка, якщо Tracking Server не запущено."""
    try:
        mlflow.search_experiments(max_results=1)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"MLflow Tracking Server недоступний за адресою {tracking_uri}.\n"
            f"Запустіть: docker compose -f configs/mlflow/compose.yaml up -d\n"
            f"Деталі: {exc}"
        )


def find_metric_columns(df: pd.DataFrame) -> dict:
    columns = {}
    for metric_name, prefix in METRIC_PREFIXES.items():
        matches = [col for col in df.columns if col.lower().startswith(prefix.lower())]
        if not matches:
            raise ValueError(f"Metric {metric_name} not found in results.csv")
        columns[metric_name] = matches[0]
    return columns


def log_yolo_metrics(run_dir: Path) -> dict:
    """Метрики за кожну епоху (step = номер епохи) + підсумок найкращої епохи."""
    results_path = run_dir / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(results_path)
    df = pd.read_csv(results_path)
    df.columns = df.columns.str.strip()
    columns = find_metric_columns(df)
    losses = [col for col in LOSS_COLUMNS if col in df.columns]

    for index, row in df.iterrows():
        epoch = int(row["epoch"]) if "epoch" in df.columns else index + 1
        values = {name: float(row[col]) for name, col in columns.items()}
        values.update({col: float(row[col]) for col in losses})
        # одним запитом за епоху замість окремого запиту на кожну метрику
        mlflow.log_metrics({k: v for k, v in values.items() if math.isfinite(v)}, step=epoch)

    best_idx = df[columns["mAP50_95"]].idxmax()
    best = df.loc[best_idx]
    summary = {
        "best_epoch": int(best["epoch"]) if "epoch" in df.columns else int(best_idx) + 1,
        "best_precision": float(best[columns["precision"]]),
        "best_recall": float(best[columns["recall"]]),
        "best_mAP50": float(best[columns["mAP50"]]),
        "best_mAP50_95": float(best[columns["mAP50_95"]]),
    }
    mlflow.log_metrics(summary)
    return summary


def log_yolo_artifacts(run_dir: Path) -> None:
    artifact_files = {
        "results.csv": "metrics",
        "results.png": "plots",
        "confusion_matrix.png": "plots",
        "confusion_matrix_normalized.png": "plots",
        "BoxPR_curve.png": "plots",
        "BoxF1_curve.png": "plots",
        "args.yaml": "metadata",
        "run_metadata.json": "metadata",
    }
    for filename, destination in artifact_files.items():
        path = run_dir / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path=destination)
    for filename in ["best.pt", "last.pt"]:
        path = run_dir / "weights" / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="model")


def main():
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {data_path}")
    if args.name is None:
        args.name = create_experiment_name(args.model)

    # Вбудовану інтеграцію Ultralytics вимикаємо: вона сама відкриває і ЗАКРИВАЄ
    # MLflow Run, а ми логуємо в свій Run вручну
    settings.update({"mlflow": False})

    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    check_server(tracking_uri)
    experiment = mlflow.set_experiment(args.experiment)

    print("Starting YOLO training with MLflow tracking")
    print(f"Tracking URI: {tracking_uri}")
    print(f"MLflow experiment: {args.experiment} (id={experiment.experiment_id})")
    print(f"Run name: {args.name}")

    git_commit = get_git_commit()
    with mlflow.start_run(run_name=args.name) as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")

        # Параметри логуємо ДО навчання: якщо навчання впаде, умови запуску вже збережені
        mlflow.log_params({
            "model": args.model,
            "data": args.data,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "patience": args.patience,
        })
        mlflow.set_tags({
            "dataset.name": "Construction-PPE-small",
            "dataset.revision": git_commit,
            "dataset.dvc_md5": get_dvc_md5(data_path),
            "git.commit": git_commit,
            "git.branch": git("branch", "--show-current"),
            "git.dirty": get_git_dirty(),
            "model.family": "YOLO11",
            "task": "object_detection",
            "environment": "python-script",
            "device": args.device,
            "ultralytics.version": ultralytics.__version__,
            "torch.version": torch.__version__,
        })

        model = YOLO(args.model)
        start = time.perf_counter()
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=args.project,
            name=args.name,
            patience=args.patience,
        )
        train_minutes = (time.perf_counter() - start) / 60

        run_dir = Path(model.trainer.save_dir)
        save_run_metadata(run_dir, args, extra={
            "mlflow_tracking_uri": tracking_uri,
            "mlflow_experiment": args.experiment,
            "mlflow_run_id": run_id,
        })

        # Додаткові параметри, які YOLO визначив сам (видно лише після навчання)
        train_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
        mlflow.log_params({k: train_args.get(k) for k in ["workers", "optimizer", "seed", "close_mosaic"]})

        summary = log_yolo_metrics(run_dir)
        mlflow.log_metric("training_time_min", round(train_minutes, 2))
        log_yolo_artifacts(run_dir)

    print()
    print("Training completed")
    print(f"Results saved to: {run_dir}")
    print(f"Best epoch: {summary['best_epoch']}, mAP50-95 = {summary['best_mAP50_95']:.4f}, "
          f"time = {train_minutes:.1f} min")
    print(f"MLflow Run ID: {run_id}")
    print(f"MLflow UI: http://localhost:5000/#/experiments/{experiment.experiment_id}/runs/{run_id}")


if __name__ == "__main__":
    main()
