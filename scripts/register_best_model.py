"""Порівняння запусків і реєстрація найкращої моделі в MLflow Model Registry (ЛР4).

1. Виводить таблицю всіх завершених Run експерименту (дані для звіту).
2. Обирає Run з найбільшою best_mAP50_95.
3. Створює нову версію зареєстрованої моделі з артефактів model/ цього Run,
   призначає alias (champion) і стадію (Staging).

Приклад:
    python scripts/register_best_model.py --stage Staging
"""
from argparse import ArgumentParser
import os
import warnings

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def parse_args():
    parser = ArgumentParser(description="Compare runs and register the best YOLO model in MLflow Model Registry")
    parser.add_argument("--experiment", type=str, default="Construction-PPE-YOLO-Automated")
    parser.add_argument("--model-name", type=str, default="construction-ppe-yolo11n")
    parser.add_argument("--metric", type=str, default="best_mAP50_95", help="Metric used to choose the best run")
    parser.add_argument("--alias", type=str, default="champion")
    parser.add_argument("--stage", type=str, default="Staging", choices=["Staging", "Production", "Archived", "None"])
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Only print the comparison table")
    return parser.parse_args()


def fmt(value, digits=4):
    return "-" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def print_table(runs) -> None:
    head = ["run name", "epochs", "imgsz", "batch", "best ep", "P", "R", "mAP50", "mAP50-95", "time, min"]
    rows = []
    for r in runs:
        p, m = r.data.params, r.data.metrics
        rows.append([
            r.info.run_name, p.get("epochs"), p.get("imgsz"), p.get("batch"),
            fmt(m.get("best_epoch"), 0), fmt(m.get("best_precision")), fmt(m.get("best_recall")),
            fmt(m.get("best_mAP50")), fmt(m.get("best_mAP50_95")), fmt(m.get("training_time_min"), 1),
        ])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    line = lambda cells: "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))  # noqa: E731
    print(line(head))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(line(row))


def create_version(client: MlflowClient, name: str, run, description: str):
    """Нова версія моделі з артефактів model/ (best.pt, last.pt) обраного Run."""
    run_id = run.info.run_id
    tags = {
        "run_name": run.info.run_name,
        "best_mAP50_95": fmt(run.data.metrics.get("best_mAP50_95")),
        "git.commit": run.data.tags.get("git.commit", "unknown"),
        "dataset.dvc_md5": run.data.tags.get("dataset.dvc_md5", "unknown"),
    }
    try:
        return client.create_model_version(name, f"runs:/{run_id}/model", run_id=run_id,
                                           tags=tags, description=description)
    except MlflowException:
        # запасний варіант: пряма адреса артефактів Run
        return client.create_model_version(name, f"{run.info.artifact_uri}/model", run_id=run_id,
                                           tags=tags, description=description)


def main():
    args = parse_args()
    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(args.experiment)
    if experiment is None:
        raise SystemExit(f"Experiment not found: {args.experiment}")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{args.metric} DESC"],
    )
    runs = [r for r in runs if args.metric in r.data.metrics]
    if not runs:
        raise SystemExit(f"No finished runs with metric {args.metric} in {args.experiment}")

    print(f"Experiment: {args.experiment} (id={experiment.experiment_id}), runs: {len(runs)}\n")
    print_table(runs)
    best = runs[0]
    print(f"\nBest run by {args.metric}: {best.info.run_name} ({best.info.run_id}), "
          f"{args.metric} = {best.data.metrics[args.metric]:.4f}")
    if args.dry_run:
        return

    try:
        client.get_registered_model(args.model_name)
    except MlflowException:
        client.create_registered_model(
            args.model_name,
            description="YOLO11n, Construction-PPE-small: detection of PPE and PPE violations",
        )
    version = create_version(client, args.model_name, best,
                             description=f"Best run {best.info.run_name} by {args.metric}")

    # Аліаси - сучасний механізм MLflow 3; стадії збережено для сумісності з методичкою
    client.set_registered_model_alias(args.model_name, args.alias, version.version)
    client.set_model_version_tag(args.model_name, version.version, "stage", args.stage)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            client.transition_model_version_stage(args.model_name, version.version, stage=args.stage)
        stage_note = f"stage = {args.stage}"
    except Exception as exc:  # noqa: BLE001
        stage_note = f"stage set as tag only ({type(exc).__name__})"

    print(f"Registered model: {args.model_name}, version {version.version}, "
          f"alias @{args.alias}, {stage_note}")
    print(f"Model URI: models:/{args.model_name}@{args.alias}")


if __name__ == "__main__":
    main()
