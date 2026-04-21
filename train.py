"""Скрипт для обучения модели YOLOv11 на датасете COCO128."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET,
    DEFAULT_DEVICE,
    DEFAULT_EPOCHS,
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MODEL,
    DEFAULT_WORKERS,
    TRAIN_RUNS_DIR,
)
from utils import ensure_directories, save_text


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""

    parser = argparse.ArgumentParser(
        description="Обучение модели YOLOv11 на датасете COCO128."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Базовая модель.")
    parser.add_argument("--data", default=DEFAULT_DATASET, help="Конфиг датасета.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Количество эпох.",
    )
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
        default=DEFAULT_EXPERIMENT_NAME,
        help="Имя папки эксперимента.",
    )
    return parser.parse_args()


def build_train_kwargs(args: argparse.Namespace) -> dict:
    """Собирает параметры для запуска обучения."""

    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(TRAIN_RUNS_DIR),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device
    return train_kwargs


def create_training_report(run_dir: Path) -> None:
    """Сохраняет краткий текстовый отчет после обучения."""

    report_text = "\n".join(
        [
            "Обучение завершено.",
            f"Папка запуска: {run_dir}",
            f"Лучшие веса: {run_dir / 'weights' / 'best.pt'}",
            f"Последние веса: {run_dir / 'weights' / 'last.pt'}",
        ]
    )
    save_text(run_dir / "training_summary.txt", report_text)


def main() -> int:
    """Запускает обучение модели."""

    args = parse_args()
    ensure_directories()

    if args.epochs < 1:
        print("Ошибка: количество эпох должно быть больше 0.")
        return 1

    if args.batch < 1:
        print("Ошибка: размер батча должен быть больше 0.")
        return 1

    try:
        model = YOLO(args.model)
        model.train(**build_train_kwargs(args))
        run_dir = TRAIN_RUNS_DIR / args.name
        create_training_report(run_dir)
        print(f"Обучение завершено. Результаты сохранены в: {run_dir}")
        return 0
    except Exception as error:
        print(f"Ошибка во время обучения: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
