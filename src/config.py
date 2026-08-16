"""Access to config.yaml and the project's directory layout."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(*parts: str) -> Path:
    """Resolve a config-relative path (e.g. 'data/interim/manifest.csv') to an absolute one."""
    return PROJECT_ROOT.joinpath(*parts)


def project_root_relative(path: Path) -> str:
    """Display form of a path: relative to the project root when it lives inside it."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def config_path(section: str, key: str) -> Path:
    """Resolve a path recorded in config.yaml, e.g. config_path('paths', 'manifest')."""
    return project_path(load_config()[section][key])
