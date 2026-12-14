#!/usr/bin/env python3
"""Створення малого YOLO-датасету construction-ppe-small з повного Construction-PPE.

Скрипт випадково (з фіксованим seed) вибирає частину зображень з train/val/test,
копіює їх разом з label-файлами в нову структуру images/ + labels/
і формує для неї окремий data.yaml.

Якщо в повному датасеті немає підмножини test (актуальна версія архіву Ultralytics
містить лише train і val), тестова частина береться з val без перетину з малим val.

Приклади:
    python scripts/create_construction_ppe_subset.py
    python scripts/create_construction_ppe_subset.py --train 50 --val 20 --test 20 --overwrite
"""

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a small YOLO subset of the Construction-PPE dataset"
    )
    parser.add_argument("--source", default="datasets/construction-ppe",
                        help="коренева директорія повного датасету")
    parser.add_argument("--output", default="datasets/construction-ppe-small",
                        help="директорія для малого датасету")
    parser.add_argument("--train", type=int, default=100, help="кількість зображень train")
    parser.add_argument("--val", type=int, default=30, help="кількість зображень val")
    parser.add_argument("--test", type=int, default=30, help="кількість зображень test")
    parser.add_argument("--seed", type=int, default=42, help="seed для відтворюваного вибору")
    parser.add_argument("--overwrite", action="store_true",
                        help="перестворити output, якщо директорія вже існує")
    return parser.parse_args()


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def load_class_names(source):
    """Читає назви класів з data.yaml повного датасету."""
    yaml_path = source / "data.yaml"
    if not yaml_path.exists():
        fail(f"не знайдено {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    names = data.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not names:
        fail(f"у {yaml_path} немає списку names")
    return {int(class_id): name for class_id, name in names.items()}


def list_image_label_pairs(source, split):
    """Повертає відсортований список пар (зображення, label) для підмножини.

    Зображення без відповідного .txt-файлу пропускаються.
    """
    images_dir = source / "images" / split
    labels_dir = source / "labels" / split
    if not images_dir.is_dir():
        return []
    pairs, skipped = [], 0
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
        else:
            skipped += 1
    if skipped:
        print(f"[{split}] пропущено зображень без label-файлу: {skipped}")
    return pairs


def take_sample(rng, pool, count, split):
    if count > len(pool):
        fail(f"для {split} запитано {count} зображень, а доступно лише {len(pool)}")
    return rng.sample(pool, count)


def copy_pairs(pairs, output, split):
    images_out = output / "images" / split
    labels_out = output / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in pairs:
        shutil.copy2(image_path, images_out / image_path.name)
        shutil.copy2(label_path, labels_out / label_path.name)


def count_objects(pairs):
    counter = Counter()
    for _, label_path in pairs:
        with open(label_path, "r", encoding="utf-8") as file:
            for line in file:
                parts = line.split()
                if parts:
                    counter[int(float(parts[0]))] += 1
    return counter


def write_data_yaml(output, names):
    data = {
        "path": output.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    with open(output / "data.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def main():
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)

    if not source.is_dir():
        fail(f"директорія повного датасету не існує: {source}")
    if output.exists():
        if not args.overwrite:
            fail(f"{output} вже існує; додайте --overwrite, щоб створити заново")
        shutil.rmtree(output)

    names = load_class_names(source)
    rng = random.Random(args.seed)
    pools = {split: list_image_label_pairs(source, split) for split in SPLITS}

    selected = {"train": take_sample(rng, pools["train"], args.train, "train")}
    if pools["test"]:
        selected["val"] = take_sample(rng, pools["val"], args.val, "val")
        selected["test"] = take_sample(rng, pools["test"], args.test, "test")
    else:
        print("У повному датасеті немає підмножини test: "
              "test формується з val без перетину з малим val.")
        picked = take_sample(rng, pools["val"], args.val + args.test, "val+test")
        selected["val"] = picked[:args.val]
        selected["test"] = picked[args.val:]

    for split, pairs in selected.items():
        copy_pairs(pairs, output, split)
    write_data_yaml(output, names)

    # Підсумок
    counters = {split: count_objects(pairs) for split, pairs in selected.items()}
    print(f"\nСтворено датасет: {output}  (seed={args.seed})")
    print(f"{'split':<6} {'images':>7} {'labels':>7} {'objects':>8}")
    for split, pairs in selected.items():
        print(f"{split:<6} {len(pairs):>7} {len(pairs):>7} {sum(counters[split].values()):>8}")

    print(f"\n{'id':>3} {'class':<12} {'train':>6} {'val':>6} {'test':>6}")
    for class_id, name in names.items():
        row = [counters[split].get(class_id, 0) for split in ("train", "val", "test")]
        print(f"{class_id:>3} {name:<12} {row[0]:>6} {row[1]:>6} {row[2]:>6}")

    missing = [names[c] for c in names if counters["train"].get(c, 0) == 0]
    if missing:
        print(f"\nУВАГА: у train немає об'єктів класів: {', '.join(missing)}")
    print(f"\ndata.yaml: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
