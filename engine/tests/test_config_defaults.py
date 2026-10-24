# -*- coding: utf-8 -*-
"""config.example.yaml says it is the built-in defaults; keep that true.

The example is copied to config.yaml on first launch, so whatever it says is
what actually runs. When it and config.py disagreed — the VAD threshold was 0.5
in one and 0.3 in the other — anyone reading the code was told the wrong value.
"""

from typing import Any

import yaml

from jarvis import paths
from jarvis.config import Settings


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b)):
            out += _differences(a.get(key), b.get(key), f"{path}.{key}" if path else key)
        return out
    return [] if a == b else [f"{path}: example={a!r} code={b!r}"]


def test_the_example_config_is_the_built_in_defaults():
    raw = yaml.safe_load(paths.CONFIG_EXAMPLE.read_text(encoding="utf-8")) or {}
    from_example = Settings.model_validate(raw).model_dump()
    built_in = Settings().model_dump()
    drift = _differences(from_example, built_in)
    assert not drift, "config.example.yaml and config.py disagree:\n  " + "\n  ".join(drift)
