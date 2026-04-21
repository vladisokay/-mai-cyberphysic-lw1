"""Скрипт для оценки качества обученной модели."""

from __future__ import annotations

import argparse
import sys

from ultralytics import YOLO

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET,
    DEFAULT_DEVICE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_VAL_NAME,
    DEFAULT_WORKERS,
    REPORTS_DIR,
    VAL_RUNS_DIR,
)
from utils import ensure_directories, format_metrics, resolve_weights_path, save_json, save_text


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""

    parser = argparse.ArgumentParser(
        description="Валидация обученной модели YOLOv11 на датасете COCO128."
    )
    parser.add_argument("--weights", default=None, help="Путь к файлу best.pt.")
    parser.add_argument("--data", default=DEFAULT_DATASET, help="Конфиг датасета.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Размер изображения.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Размер батча.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Количество воркеров для загрузки данных.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Устройство для запуска, например cpu, 0 или 0,1.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_VAL_NAME,
        help="Имя папки с результатами валидации.",
    )
    return parser.parse_args()


def build_val_kwargs(args: argparse.Namespace) -> dict:
    """Собирает параметры для запуска валидации."""

    validation_kwargs = {
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "split": "val",
        "project": str(VAL_RUNS_DIR),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        validation_kwargs["device"] = args.device
    return validation_kwargs


def extract_metrics(metrics) -> dict[str, float]:
    """Достает основные метрики из объекта валидации ultralytics."""

    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def main() -> int:
    """Запускает оценку качества модели и сохраняет отчет."""

    args = parse_args()
    ensure_directories()

    if args.batch < 1:
        print("Ошибка: размер батча должен быть больше 0.")
        return 1

    try:
        weights_path = resolve_weights_path(args.weights)
        model = YOLO(str(weights_path))
        metrics = model.val(**build_val_kwargs(args))
        metrics_dict = extract_metrics(metrics)

        json_report = REPORTS_DIR / "validation_metrics.json"
        text_report = REPORTS_DIR / "validation_metrics.txt"

        save_json(json_report, metrics_dict)
        save_text(text_report, format_metrics(metrics_dict))

        print("Валидация завершена.")
        print(f"Использованные веса: {weights_path}")
        print(f"Метрики сохранены в: {json_report}")
        return 0
    except FileNotFoundError as error:
        print(f"Ошибка: {error}")
        return 1
    except Exception as error:
        print(f"Ошибка во время валидации: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
