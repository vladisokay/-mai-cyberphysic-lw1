"""Скрипт для инференса модели YOLOv11 на нескольких изображениях."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_DATASET,
    DEFAULT_DEVICE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PREDICT_IMAGES,
    DEFAULT_PREDICT_NAME,
    REPORTS_DIR,
    SAMPLE_OUTPUTS_DIR,
)
from utils import (
    collect_default_inference_sources,
    ensure_directories,
    resolve_weights_path,
    save_text,
)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""

    parser = argparse.ArgumentParser(
        description="Инференс обученной модели YOLOv11 на нескольких изображениях."
    )
    parser.add_argument("--weights", default=None, help="Путь к файлу best.pt.")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Пути к изображениям для инференса.",
    )
    parser.add_argument("--data", default=DEFAULT_DATASET, help="Конфиг датасета.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Размер изображения.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Порог уверенности.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_PREDICT_IMAGES,
        help="Сколько изображений брать по умолчанию.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Устройство для запуска, например cpu, 0 или 0,1.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_PREDICT_NAME,
        help="Имя папки с результатами инференса.",
    )
    return parser.parse_args()


def resolve_sources(args: argparse.Namespace) -> list[str]:
    """Возвращает список изображений для инференса."""

    if args.sources:
        missing_paths = [path for path in args.sources if not Path(path).exists()]
        if missing_paths:
            raise FileNotFoundError(
                f"Не найдены изображения: {', '.join(missing_paths)}"
            )
        return args.sources

    return collect_default_inference_sources(args.data, args.limit)


def build_predict_kwargs(args: argparse.Namespace, sources: list[str]) -> dict:
    """Собирает параметры для запуска инференса."""

    predict_kwargs = {
        "source": sources,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "save": True,
        "project": str(SAMPLE_OUTPUTS_DIR),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        predict_kwargs["device"] = args.device
    return predict_kwargs


def create_inference_report(output_dir: Path, sources: list[str]) -> None:
    """Сохраняет короткий текстовый отчет по инференсу."""

    lines = [
        "Инференс завершен.",
        f"Папка с результатами: {output_dir}",
        "Обработанные изображения:",
    ]
    lines.extend(sources)
    save_text(REPORTS_DIR / "inference_summary.txt", "\n".join(lines))


def main() -> int:
    """Запускает инференс модели и сохраняет результаты."""

    args = parse_args()
    ensure_directories()

    if args.limit < 1:
        print("Ошибка: количество изображений должно быть больше 0.")
        return 1

    if not 0 <= args.conf <= 1:
        print("Ошибка: порог уверенности должен быть в диапазоне от 0 до 1.")
        return 1

    try:
        weights_path = resolve_weights_path(args.weights)
        sources = resolve_sources(args)
        model = YOLO(str(weights_path))
        model.predict(**build_predict_kwargs(args, sources))
        output_dir = SAMPLE_OUTPUTS_DIR / args.name
        create_inference_report(output_dir, sources)
        print("Инференс завершен.")
        print(f"Использованные веса: {weights_path}")
        print(f"Результаты сохранены в: {output_dir}")
        return 0
    except FileNotFoundError as error:
        print(f"Ошибка: {error}")
        return 1
    except Exception as error:
        print(f"Ошибка во время инференса: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
