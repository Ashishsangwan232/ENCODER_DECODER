"""
paths.py — one place that knows where the project lives.

Why: on Windows the project is at G:\\NLP_project2, on Kaggle it is e.g.
/kaggle/working/NLP_project2. Using pathlib and finding the root from THIS
file's location means no hard-coded paths anywhere.
"""
from pathlib import Path

# This file is  <root>/src/utils/paths.py  ->  go up 3 levels to reach <root>.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def project_path(relative: str | Path) -> Path:
    """Turn a path written relative to the project root (e.g. 'data/raw')
    into a full absolute path that works on any operating system."""
    return PROJECT_ROOT / Path(relative)
