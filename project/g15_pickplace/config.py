"""Configuration loading (practice.md TODO P1).

* Paths inside YAML are resolved relative to the project root (the folder holding
  `config/`, `models/`, `g15_pickplace/`); `~` is expanded explicitly.
* `extends: other.yaml` deep-merges this file on top of another config file.
* Required values left as `null` raise an error instead of silently becoming 0.
* `save_resolved()` writes the full merged config into a run folder.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED = (
    "task.spawn_x_m", "task.spawn_y_m", "task.spawn_yaw_rad", "task.goal_center_xy_m",
    "task.goal_side_m", "task.time_limit_s", "task.hold_time_s", "task.cube_size_m",
    "task.surface_z_m", "task.lift_min_height_m", "task.resting_tolerance_m",
    "model.scene", "model.initial_qpos",
    "control.policy_period_s", "control.action_scale_xy_m", "control.approach_height_m",
    "control.grasp_height_m", "control.transport_height_m", "control.place_height_m",
    "control.xy_tolerance_m", "control.z_tolerance_m", "control.gripper_open_rad",
    "control.gripper_closed_rad",
    "observation.error_scale_m", "observation.version",
)


class ConfigError(ValueError):
    pass


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(str(path)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    if path in seen:
        raise ConfigError(f"circular 'extends' at {path}")
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _deep_merge(_read((path.parent / parent).resolve(), seen + (path,)), data)


def get(config: dict, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing config key: {dotted}")
        node = node[part]
    return node


def load_config(path: str | Path, required: tuple[str, ...] = REQUIRED) -> dict:
    config_path = resolve_path(path)
    config = _read(config_path)
    missing = [key for key in required if _get_or_none(config, key) is None]
    if missing:
        raise ConfigError(
            f"{config_path}: required values are null or missing: {', '.join(missing)}. "
            "Fill them from the real-robot check (practice.md section 8)."
        )
    config["_source"] = str(config_path)
    return config


def _get_or_none(config: dict, dotted: str) -> Any:
    try:
        return get(config, dotted)
    except ConfigError:
        return None


def save_resolved(config: dict, run_directory: Path) -> Path:
    output = Path(run_directory) / "config_resolved.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output
