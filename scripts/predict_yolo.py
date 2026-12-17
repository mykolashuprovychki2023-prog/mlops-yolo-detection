"""Прогнозування навченою моделлю YOLO (ЛР3).

Приклад:
    python scripts/predict_yolo.py \
        --model runs/detect/lab03_script/yolo11n_construction_ppe_small/weights/best.pt \
        --source datasets/construction-ppe-small/images/test \
        --project lab03_prediction --name predictions_best_model
"""
from argparse import ArgumentParser
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = ArgumentParser(description="Run prediction using a trained YOLO model")
    parser.add_argument("--model", type=str, required=True, help="Path to trained YOLO model")
    parser.add_argument("--source", type=str, default="datasets/construction-ppe-small/images/test",
                        help="Path to image, directory, or video")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size")
    # відносний project -> runs/detect/<project>
    parser.add_argument("--project", type=str, default="lab03_prediction",
                        help="Directory for prediction results")
    parser.add_argument("--name", type=str, default="predictions_best_model", help="Prediction run name")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    source_path = Path(args.source)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not source_path.exists():
        raise FileNotFoundError(f"Prediction source not found: {source_path}")

    model = YOLO(str(model_path))
    results = model.predict(
        source=str(source_path),
        conf=args.conf,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        save=True,
        exist_ok=True,  # повторний запуск перезаписує ту саму теку, без суфіксів -2
    )

    # Фактичний каталог, куди YOLO зберіг зображення
    prediction_dir = Path(results[0].save_dir) if results else Path(args.project) / args.name
    detections = sum(len(r.boxes) for r in results)
    print("Prediction completed")
    print(f"Images processed: {len(results)}")
    print(f"Detections (conf >= {args.conf}): {detections}")
    print(f"Results saved to: {prediction_dir}")


if __name__ == "__main__":
    main()
