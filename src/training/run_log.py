"""Run folder + metric logging: TensorBoard (live) and CSV -> matplotlib PNG (reports).

runs/<YYYYmmdd-HHMMSS>_<exp>/
├── config.yaml     fully resolved config (to_dict), reloadable with from_dict
├── metrics.csv     one row per PPO update
├── curves.png      matplotlib summary of metrics.csv
├── tb/             TensorBoard event files
└── ckpt/           checkpoints (see checkpoint.py)
"""
import csv
import math
from datetime import datetime
from pathlib import Path

import yaml

from src.configs import from_dict, to_dict

# episode metrics are only meaningful for updates in which at least one episode ended
EPISODE_KEYS = ("return", "success_rate", "ep_len")


def make_run_dir(runs_root, exp_name, cfg, now=None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(runs_root) / f"{stamp}_{exp_name}"
    (run_dir / "tb").mkdir(parents=True)
    (run_dir / "ckpt").mkdir()
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
    return run_dir


def load_run_config(run_dir):
    with open(Path(run_dir) / "config.yaml", encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))


class MetricLogger:
    """log(env_step, metrics) -> TensorBoard scalars + one CSV row. Appends on resume."""

    def __init__(self, run_dir, csv_name="metrics.csv"):
        from tensorboardX import SummaryWriter   # imported here so the rest of the module needs no TB
        self.run_dir = Path(run_dir)
        self.tb = SummaryWriter(str(self.run_dir / "tb"), filename_suffix=f".{Path(csv_name).stem}")
        self.csv_path = self.run_dir / csv_name
        self._fields = None
        if self.csv_path.exists():                                       # resuming: keep the header
            with open(self.csv_path, encoding="utf-8") as f:
                self._fields = next(csv.reader(f), None)

    def log(self, env_step: int, metrics: dict):
        row = {"env_step": int(env_step), **{k: float(v) for k, v in metrics.items()}}
        if row.get("episodes", 1) == 0:                                  # no finished episode: blank, not 0
            for k in EPISODE_KEYS:
                row[k] = math.nan
        for k, v in row.items():
            if k != "env_step" and not math.isnan(v):
                self.tb.add_scalar(k, v, env_step)
        if self._fields is None:
            self._fields = list(row)
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self._fields)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["" if math.isnan(row.get(k, math.nan)) else row[k] for k in self._fields])

    def close(self):
        self.tb.close()


def read_metrics(csv_path) -> dict:
    """metrics.csv -> {column: list of float (nan where blank)}."""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) if r[k] != "" else math.nan for r in rows] for k in (rows[0] if rows else [])}


def plot_metrics(csv_path, out_png=None, keys=("return", "success_rate", "ep_len", "entropy",
                                                "loss/critic", "approx_kl", "clip_frac", "sps")):
    """Grid of metric curves vs env steps, saved as PNG (for reports and quick looks)."""
    import matplotlib
    matplotlib.use("Agg")                       # no display needed
    import matplotlib.pyplot as plt

    data = read_metrics(csv_path)
    keys = [k for k in keys if k in data]
    out_png = Path(out_png or Path(csv_path).with_name("curves.png"))
    cols = 4
    rows = max(1, math.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    x = [s / 1e6 for s in data.get("env_step", [])]
    for ax, k in zip(axes.flat, keys):
        ax.plot(x, data[k], lw=1.2)
        ax.set_title(k)
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png
