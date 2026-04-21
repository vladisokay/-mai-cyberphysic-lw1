"""Общие настройки проекта для лабораторной работы."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLE_OUTPUTS_DIR = PROJECT_ROOT / "sample_outputs"
RUNS_DIR = PROJECT_ROOT / "runs"
TRAIN_RUNS_DIR = RUNS_DIR / "train"
VAL_RUNS_DIR = RUNS_DIR / "val"

DEFAULT_MODEL = "yolo11n.pt"
DEFAULT_DATASET = "coco128.yaml"
DEFAULT_EXPERIMENT_NAME = "yolo11_coco128_lab1"
DEFAULT_VAL_NAME = "yolo11_coco128_lab1_val"
DEFAULT_PREDICT_NAME = "yolo11_coco128_lab1_predict"

DEFAULT_EPOCHS = 3
DEFAULT_IMAGE_SIZE = 640
DEFAULT_BATCH_SIZE = 8
DEFAULT_WORKERS = 0
DEFAULT_CONFIDENCE = 0.25
DEFAULT_PREDICT_IMAGES = 3
DEFAULT_DEVICE = None
