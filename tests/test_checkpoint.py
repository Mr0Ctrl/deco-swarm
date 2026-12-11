import dataclasses
import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

from src.configs import load_all
from src.envs.toy import ReachTargetEnv
from src.training.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from src.training.ppo import make_train
from src.training.run_log import MetricLogger, load_run_config, make_run_dir, plot_metrics, read_metrics

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_all(CONFIGS)


def toy_trainer(updates_per_chunk=2, total_updates=8):
    t = CFG.train
    ppo = dataclasses.replace(t.ppo, num_envs=8, num_steps=16, num_minibatches=2,
                              total_timesteps=8 * 16 * total_updates)
    train = dataclasses.replace(t, ppo=ppo, model=dataclasses.replace(t.model, hidden=16),
                                log=dataclasses.replace(t.log, updates_per_chunk=updates_per_chunk))
    return make_train(train, ReachTargetEnv())


def assert_same_params(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)


# ---- 2.5.2 run folder ----
def test_run_dir_and_config_roundtrip(tmp_path):
    cfg = load_all(CONFIGS, experiment="f2_1v0_mlp")
    run = make_run_dir(tmp_path, "f2_1v0_mlp", cfg)
    assert (run / "tb").is_dir() and (run / "ckpt").is_dir() and run.name.endswith("_f2_1v0_mlp")
    assert load_run_config(run) == cfg


# ---- 2.5.3 logging ----
def test_logger_writes_csv_tb_and_plot(tmp_path):
    log = MetricLogger(tmp_path)
    log.log(100, {"episodes": 0, "return": 0.0, "success_rate": 0.0, "entropy": 3.9})
    log.log(200, {"episodes": 5, "return": 1.5, "success_rate": 0.4, "entropy": 3.5})
    log.close()
    data = read_metrics(tmp_path / "metrics.csv")
    assert data["env_step"] == [100, 200] and data["entropy"] == [3.9, 3.5]
    assert math.isnan(data["return"][0]) and data["return"][1] == 1.5   # no episode ended -> blank, not 0
    assert any((tmp_path / "tb").iterdir())
    assert plot_metrics(tmp_path / "metrics.csv").exists()


# ---- 2.5.4 save / load ----
def test_save_load_bit_identical(tmp_path):
    tr = toy_trainer()
    runner, _ = tr.train_chunk(tr.init(jax.random.key(0)))
    save_checkpoint(tmp_path, runner, update=2, env_steps=256, cfg=CFG, extra={"exp": "toy"})
    loaded, meta = load_checkpoint(tmp_path, tr.init(jax.random.key(99)))     # different fresh structure
    assert meta["update"] == 2 and meta["exp"] == "toy" and meta["sim_contract"] == "v2"
    assert_same_params(runner.train_state.params, loaded.train_state.params)
    assert_same_params(runner.train_state.opt_state, loaded.train_state.opt_state)
    assert int(loaded.train_state.step) == int(runner.train_state.step)
    np.testing.assert_array_equal(jax.random.key_data(loaded.key), jax.random.key_data(runner.key))


def test_contract_mismatch_raises(tmp_path):
    tr = toy_trainer()
    runner = tr.init(jax.random.key(0))
    save_checkpoint(tmp_path, runner, update=0, env_steps=0, cfg=CFG)
    meta = json.loads((tmp_path / "latest.json").read_text())
    meta["sim_contract"] = "v1"
    (tmp_path / "latest.json").write_text(json.dumps(meta))
    with pytest.raises(CheckpointError, match="SIM_CONTRACT"):
        load_checkpoint(tmp_path, runner)


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(CheckpointError, match="no checkpoint"):
        load_checkpoint(tmp_path, toy_trainer().init(jax.random.key(0)))


# ---- 2.5.5 resume: env state is saved too, so resuming is exact ----
def test_resume_equals_continuous(tmp_path):
    tr = toy_trainer()
    straight = tr.init(jax.random.key(0))
    for _ in range(4):
        straight, _ = tr.train_chunk(straight)

    r = tr.init(jax.random.key(0))
    for _ in range(2):
        r, _ = tr.train_chunk(r)
    save_checkpoint(tmp_path, r, update=4, env_steps=512, cfg=CFG)
    r, _ = load_checkpoint(tmp_path, tr.init(jax.random.key(123)))
    for _ in range(2):
        r, _ = tr.train_chunk(r)
    assert_same_params(straight.train_state.params, r.train_state.params)
