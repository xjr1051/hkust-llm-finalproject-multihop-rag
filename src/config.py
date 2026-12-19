"""Configuration loader.

Loads ``config/config.json`` and overlays any matching environment variables
prefixed with ``RAG_`` using a dotted path (``RAG_MODEL__MODEL_NAME``,
``RAG_DATA__SEED``, etc.).  The API key is *only* read from the environment
variable named by ``model.api_key_env`` at call time and is never serialised.

This keeps every tunable in one place and produces an unambiguous JSON snapshot
for the reproducibility package.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _deep_get(cfg: dict[str, Any], dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.lower().split("__"):
        if isinstance(node, dict):
            node = node.get(part)
        else:
            return None
    return node


def _deep_set(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.lower().split("__")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _coerce(value: str) -> Any:
    """Best-effort type coercion of an environment string."""
    v = value.strip()
    if v == "":
        return ""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_coerce(x) for x in inner.split(",")]
    return v


class Config:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "r", encoding="utf-8") as fh:
            self._data: dict[str, Any] = json.load(fh)

        # Overlay environment variables (RAG_<SECTION>__<KEY>).
        for key, value in os.environ.items():
            if key.startswith("RAG_"):
                dotted = key[4:]
                if _deep_get(self._data, dotted) is not None or "__" in dotted:
                    _deep_set(self._data, dotted, _coerce(value))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe copy (credentials already externalised)."""
        return json.loads(json.dumps(self._data))

    def snapshot(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True)

    def api_key(self) -> str:
        env_name = self._data["model"]["api_key_env"]
        key = os.environ.get(env_name, "")
        if not key:
            raise RuntimeError(
                f"API key not found: environment variable {env_name!r} is unset. "
                "Set it before running the pipeline."
            )
        return key


def load_config(path: str | Path = "config/config.json") -> Config:
    return Config(path)
