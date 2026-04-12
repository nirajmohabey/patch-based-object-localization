"""Load YAML configuration and resolve repository root for paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Return parsed config dict. Defaults to ``configs/default.yaml`` under repo root."""
    if path is None:
        path = repo_root() / "configs" / "default.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
