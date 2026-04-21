"""Вспомогательные функции для запуска обучения, оценки и инференса."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from config import (
    DEFAULT_EXPERIMENT_NAME,
    PROJECT_ROOT,
    REPORTS_DIR,
    SAMPLE_OUTPUTS_DIR,
    TRAIN_RUNS_DIR,
    VAL_RUNS_DIR,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_directories() -> None:
    """Создает основные папки проекта, если их еще нет."""

    for directory in (REPORTS_DIR, SAMPLE_OUTPUTS_DIR, TRAIN_RUNS_DIR, VAL_RUNS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_json(file_path: Path, data: dict) -> None:
    """Сохраняет словарь в JSON-файл."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


def save_text(file_path: Path, text: str) -> None:
    """Сохраняет обычный текстовый файл."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(text, encoding="utf-8")


def resolve_weights_path(weights_path: str | None = None) -> Path:
    """Возвращает путь к весам модели, указанным вручную или найденным автоматически."""

    if weights_path:
        path = Path(weights_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Файл весов не найден: {path}")
        return path

    candidates = sorted(
        TRAIN_RUNS_DIR.rglob("best.pt"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )

    if not candidates:
        raise FileNotFoundError(
            "Не удалось найти файл best.pt. Сначала запустите обучение через train.py."
        )

    preferred = [
        path
        for path in candidates
        if path.parent.parent.name.startswith(DEFAULT_EXPERIMENT_NAME)
    ]
    return preferred[0] if preferred else candidates[0]


def collect_default_inference_sources(
    data_config: str,
    limit: int,
) -> list[str]:
    """Собирает несколько изображений из валидационной части датасета."""

    from ultralytics.data.utils import check_det_dataset

    dataset_info = check_det_dataset(data_config)
    validation_source = dataset_info.get("val")

    if validation_source is None:
        raise FileNotFoundError("В конфиге датасета не найден путь для валидации.")

    image_paths = _expand_sources(validation_source)
    if not image_paths:
        raise FileNotFoundError(
            "Не удалось найти изображения для инференса в валидационной части датасета."
        )

    return [str(path) for path in image_paths[:limit]]


def _expand_sources(source: str | Path | Iterable[str | Path]) -> list[Path]:
    """Превращает путь, список путей или txt-файл в список изображений."""

    if isinstance(source, (str, Path)):
        return _collect_from_single_source(Path(source))

    collected: list[Path] = []
    for item in source:
        collected.extend(_collect_from_single_source(Path(item)))
    return sorted({path.resolve() for path in collected})


def _collect_from_single_source(source: Path) -> list[Path]:
    """Собирает изображения из одного источника."""

    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source.resolve()]

    if source.is_file() and source.suffix.lower() == ".txt":
        items = []
        for line in source.read_text(encoding="utf-8").splitlines():
            stripped_line = line.strip()
            if not stripped_line:
                continue
            items.extend(_collect_from_single_source(Path(stripped_line)))
        return items

    if source.is_dir():
        return sorted(
            path.resolve()
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if not source.is_absolute():
        absolute_source = (PROJECT_ROOT / source).resolve()
        if absolute_source.exists():
            return _collect_from_single_source(absolute_source)

    return []


def format_metrics(metrics: dict[str, float]) -> str:
    """Готовит простой текстовый отчет по метрикам."""

    lines = ["Результаты валидации:"]
    for name, value in metrics.items():
        lines.append(f"{name}: {value:.4f}")
    return "\n".join(lines)
