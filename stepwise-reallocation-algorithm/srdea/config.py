"""Settings: one YAML file, read into a nested dictionary with attribute access."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


class Settings(dict):
    """Dictionary with attribute access; nested dictionaries are converted."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        if isinstance(v, dict) and not isinstance(v, Settings):
            v = Settings(v); self[k] = v
        return v

    def __setattr__(self, k, v):
        self[k] = v

    def with_changes(self, **changes) -> "Settings":
        """Copy with changes given as section__key=value, e.g. model__sigma=0.2."""
        s = Settings(copy.deepcopy(dict(self)))
        for key, value in changes.items():
            sec, name = key.split("__", 1)
            if name not in s[sec]:
                raise KeyError(f"unknown setting {sec}.{name}")
            s[sec][name] = value
        return s


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path) if path else ROOT / "settings.yaml"
    with open(path) as f:
        return Settings(yaml.safe_load(f))
