"""Resolve data and graph paths relative to this package."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def dataset_directory():
    return PROJECT_ROOT / "datasets"
