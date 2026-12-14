"""Artifact roots, set through environment variables."""
import os
from pathlib import Path
ROOT = Path(os.environ.get('FERMATA_ROOT', '.'))
LEGACY_ARTIFACT_ROOT = Path(os.environ.get('FERMATA_LEGACY_ROOT', '.'))
RECORDED_ROOT = os.environ.get('FERMATA_RECORDED_ROOT', '')
PROJECT = Path(__file__).resolve().parents[3]


