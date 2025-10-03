"""
Utilitários do WiseT: logging, paths e helpers.
"""

from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Iterable

# Pastas padrão
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA_DIR = ROOT / "data"
UPLOADS_DIR = ROOT / "uploads"
DASH_DIR = ROOT / "dashboards"
NOTEBOOKS_DIR = ROOT / "notebooks"
TESTS_DIR = ROOT / "tests"

ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "flac", "mp4", "aac", "wma", "webm"}

def ensure_dirs() -> None:
    for d in (DATA_DIR, UPLOADS_DIR, DASH_DIR, NOTEBOOKS_DIR, TESTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

def sanitize_list(items: Iterable[str]) -> list[str]:
    return [str(x).strip() for x in items if str(x).strip()]
