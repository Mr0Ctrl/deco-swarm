import dataclasses
import shutil
from pathlib import Path

import pytest
import yaml

from src.configs import ConfigError, load_all, require, deep_merge, from_dict, to_dict

REAL = Path(__file__).resolve().parents[1] / "configs"

@pytest.fixture
def cfg_dir(tmp_path):
    for f in REAL.glob("*.yaml"):
        shutil.copy(f, tmp_path)
    return tmp_path

def edit(cfg_dir, name, fn):
    p = cfg_dir / f"{name}.yaml"
    data = yaml.safe_load(p.read_text())
    fn(data)
    p.write_text(yaml.safe_dump(data))


def test_real_configs_load():
    cfg = load_all(REAL)
    assert cfg.agent.body.radius_m == 0.5
    assert cfg.environment.episode.score_limit == 3
    assert cfg.train.ppo.lr == 3.0e-4
    assert cfg.train.model.kind == "mlp"


def test_train_wrong_type(cfg_dir):
    edit(cfg_dir, "train", lambda d: d["ppo"].update(lr="fast"))
    with pytest.raises(ConfigError, match=r"train\.ppo\.lr: expected float"):
        load_all(cfg_dir)


def test_frozen():
    cfg = load_all(REAL)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.agent.body.radius_m = 1.0


def test_hashable():
    hash(load_all(REAL))


def test_unknown_key(cfg_dir):
    edit(cfg_dir, "agent", lambda d: d["body"].update(max_sped_mps=1.0))
    with pytest.raises(ConfigError, match=r"agent\.body.*max_sped_mps"):
        load_all(cfg_dir)


def test_missing_key(cfg_dir):
    edit(cfg_dir, "agent", lambda d: d["body"].pop("radius_m"))
    with pytest.raises(ConfigError, match=r"agent\.body.*radius_m"):
        load_all(cfg_dir)


def test_key_with_default_may_be_omitted(cfg_dir):
    """Configs saved by older runs lack newer optional keys: they load with the default."""
    edit(cfg_dir, "simulation", lambda d: d["physics"].pop("max_moving_walls"))
    assert load_all(cfg_dir).simulation.physics.max_moving_walls == 8


def test_null_required(cfg_dir):
    edit(cfg_dir, "agent", lambda d: d["tagger"].update(range_m=None))
    with pytest.raises(ConfigError, match=r"agent\.tagger\.range_m: null"):
        load_all(cfg_dir)


def test_null_optional(cfg_dir):
    edit(cfg_dir, "environment", lambda d: d["episode"].update(score_limit=None))
    assert load_all(cfg_dir).environment.episode.score_limit is None


def test_string_number(cfg_dir):
    edit(cfg_dir, "agent", lambda d: d["body"].update(radius_m="0.5"))
    with pytest.raises(ConfigError, match="expected float"):
        load_all(cfg_dir)


def test_int_to_float(cfg_dir):
    edit(cfg_dir, "agent", lambda d: d["body"].update(radius_m=1))
    r = load_all(cfg_dir).agent.body.radius_m
    assert r == 1.0 and type(r) is float


def test_require():
    with pytest.raises(ConfigError):
        require(None, "x")
    assert require(3.0, "x") == 3.0


def test_deep_merge_nested_field():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    assert deep_merge(base, {"a": {"x": 10}}) == {"a": {"x": 10, "y": 2}, "b": 3}


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"x": 1}}
    deep_merge(base, {"a": {"x": 2}})
    assert base == {"a": {"x": 1}}


def test_deep_merge_replaces_lists():
    assert deep_merge({"a": [1, 2]}, {"a": [3]}) == {"a": [3]}


def write_exp(cfg_dir, name, data):
    d = cfg_dir / "experiments"
    d.mkdir(exist_ok=True)
    (d / f"{name}.yaml").write_text(yaml.safe_dump(data))


def test_override_changes_only_given_field(cfg_dir):
    write_exp(cfg_dir, "x", {"environment": {"episode": {"team_size": 1}}})
    base, cfg = load_all(cfg_dir), load_all(cfg_dir, experiment="x")
    assert cfg.environment.episode.team_size == 1
    assert cfg.environment.episode.max_steps == base.environment.episode.max_steps
    assert cfg.agent == base.agent and cfg.train == base.train


def test_override_unknown_key(cfg_dir):
    write_exp(cfg_dir, "x", {"environment": {"episode": {"tem_size": 1}}})
    with pytest.raises(ConfigError, match=r"environment\.episode.*tem_size"):
        load_all(cfg_dir, experiment="x")


def test_override_unknown_section(cfg_dir):
    write_exp(cfg_dir, "x", {"enviroment": {}})
    with pytest.raises(ConfigError, match="enviroment"):
        load_all(cfg_dir, experiment="x")


def test_missing_experiment(cfg_dir):
    with pytest.raises(ConfigError, match="'nope' not found"):
        load_all(cfg_dir, experiment="nope")


def test_to_dict_roundtrip():
    cfg = load_all(REAL)
    assert from_dict(yaml.safe_load(yaml.safe_dump(to_dict(cfg)))) == cfg


def test_real_experiment_f2_1v0_mlp():
    cfg = load_all(REAL, experiment="f2_1v0_mlp")
    assert cfg.environment.episode.team_size == 1
    assert cfg.environment.episode.score_limit == 1