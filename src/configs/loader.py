import dataclasses
import types
import typing
from pathlib import Path

import yaml
from .schema import Configs

class ConfigError(ValueError):
    pass


def _convert(tp, value, path):
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    
    if isinstance(tp, types.UnionType):
        if value is None and type(None) in typing.get_args(tp):
            return None
        (tp, ) = [a for a in typing.get_args(tp) if a is not type(None)]
    
    if value is None:
        raise ConfigError(f"{path}: null but required")
    
    if tp is float and type(value) is int:
        return float(value)

    if type(value) is not tp:
        raise ConfigError(f"{path}: expected {tp.__name__}, got {type(value).__name__} ({value!r})")
    return value

def _build(cls, data, path):
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    unknown = data.keys() - hints.keys()
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    optional = {f.name for f in dataclasses.fields(cls)
                if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING}
    missing = hints.keys() - data.keys() - optional       # keys with a default may be omitted (older run configs)
    if missing:
        raise ConfigError(f"{path}: missing keys {sorted(missing)}")
    return cls(**{name: _convert(tp, data[name], f"{path}.{name}") for name, tp in hints.items() if name in data})

def _read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def from_dict(raw: dict) -> Configs:

    hints = typing.get_type_hints(Configs)
    unknown = raw.keys() - hints.keys()
    if unknown:
        raise ConfigError(f"unknown config sections {sorted(unknown)}")
    return Configs(**{name: _build(cls, raw.get(name), name) for name, cls in hints.items()})

def load_all(config_dir, experiment: str | None = None) -> Configs:
    """Base configs/*.yaml, optionally overlaid with configs/experiments/<experiment>.yaml."""
    config_dir = Path(config_dir)
    raw = {name: _read_yaml(config_dir / f"{name}.yaml") for name in typing.get_type_hints(Configs)}
    if experiment is not None:
        exp_dir = config_dir / "experiments"
        path = exp_dir / f"{experiment}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in exp_dir.glob("*.yaml"))
            raise ConfigError(f"experiment {experiment!r} not found in {exp_dir}, available: {available}")
        raw = deep_merge(raw, _read_yaml(path) or {})
    return from_dict(raw)

def require(value, name):
    if value is None:
        raise ConfigError(f"{name}: pending decision (null), must be set before use")
    return value

def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    
    return out

def to_dict(cfg: Configs) -> dict:
    """Configs -> plain nested dict (YAML/JSON friendly) of the fully resolved config."""
    return dataclasses.asdict(cfg)