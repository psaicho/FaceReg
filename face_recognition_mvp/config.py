from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Thresholds:
    recognized: float = 0.45
    low_confidence: float = 0.30
    uncertain: float = 0.18


@dataclass(frozen=True)
class AppConfig:
    database_path: Path = Path("data/facereg.sqlite3")
    camera_source: str | int = 0
    camera_id: str = "local-camera"
    model_version: str = "arcface-deepface-mvp"
    thresholds: Thresholds = Thresholds()


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("'\"")


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, data)]
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, raw_value = line.strip().partition(":")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if raw_value.strip():
            parent[key] = _parse_scalar(raw_value)
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return data


def load_config(path: str | Path = "config/config.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()

    raw = _load_simple_yaml(config_path)
    raw_thresholds = raw.get("thresholds", {})
    thresholds = Thresholds(
        recognized=float(raw_thresholds.get("recognized", Thresholds.recognized)),
        low_confidence=float(raw_thresholds.get("low_confidence", Thresholds.low_confidence)),
        uncertain=float(raw_thresholds.get("uncertain", Thresholds.uncertain)),
    )
    return AppConfig(
        database_path=Path(str(raw.get("database_path", AppConfig.database_path))),
        camera_source=raw.get("camera_source", AppConfig.camera_source),
        camera_id=str(raw.get("camera_id", AppConfig.camera_id)),
        model_version=str(raw.get("model_version", AppConfig.model_version)),
        thresholds=thresholds,
    )
