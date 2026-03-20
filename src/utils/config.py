"""
config.py  –  OmegaConf configuration management.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf, DictConfig


def load_config(config_path: str, overrides: list[str] | None = None) -> DictConfig:
    """Load a YAML config and apply CLI overrides."""
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def save_config(cfg: DictConfig, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        OmegaConf.save(cfg, f)


def get_nested(cfg: DictConfig, key: str, default: Any = None) -> Any:
    """Access a dotted key path, returning default if not found."""
    try:
        return OmegaConf.select(cfg, key)
    except Exception:
        return default
