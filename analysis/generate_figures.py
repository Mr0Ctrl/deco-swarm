"""Generate publication-ready figures and statistical summary for the lstm_tuning sweep.

Reads directly from:
  - runs/lstm_tuning_eval_memory.csv
  - runs/lstm_tuning_eval_memory_laps.csv
  - runs/20261231-*_lstm_tuning/<policy>/metrics.csv
  - runs/20261231-*_lstm_tuning/<policy>/curriculum.csv

Outputs:
  - analysis/figures/01_leaderboard_completion.png
  - analysis/figures/02_training_curves.png
  - analysis/figures/03_map_heatmap.png
  - analysis/figures/04_lap_times_and_memory.png
  - analysis/figures/05_parameter_sweeps.png
  - analysis/summary.md
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT_DIR = ROOT / "analysis"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAP_ORDER = [
    "s105_eval_diamond",
    "s205_eval_scatter",
    "s305_eval_narow_lanes",
    "s405_eval_labyrinth",
    "s501_twin_gates",
    "s502_sliding_doors",
    "procedural",
]
MAP_SHORT = {
    "s105_eval_diamond": "s105\ndiamond",
    "s205_eval_scatter": "s205\nscatter",
    "s305_eval_narow_lanes": "s305\nnarrow",
    "s405_eval_labyrinth": "s405\nlabyrinth",
    "s501_twin_gates": "s501\ntwin_gates",
    "s502_sliding_doors": "s502\nsliding",
    "procedural": "procedural",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "font.size": 10,
})


def load_eval_summary():
    by_pol = defaultdict(dict)
    with open(RUNS / "lstm_tuning_eval_memory.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pol = "base_s0" if r["policy"] == "base" else r["policy"]
            short = r["map"].split("/")[-1]
            by_pol[pol][short] = r
    s1_csv = RUNS / "20261231-205952_lstm_tuning" / "base" / "eval_memory.csv"
    if s1_csv.exists():
        with open(s1_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                short = r["map"].split("/")[-1]
                by_pol["base_s1"][short] = r
    return dict(by_pol)


def load_laps():
    data = defaultdict(lambda: defaultdict(lambda: {"keep": {}, "wipe": {}}))
    with open(RUNS / "lstm_tuning_eval_memory_laps.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pol = "base_s0" if r["policy"] == "base" else r["policy"]
            m = r["map"].split("/")[-1]
            mode = r["mode"]
            ep = int(r["episode"])
            vals = [float(r[f"T{k}"]) if r[f"T{k}"] != "" else np.nan for k in range(1, 5)]
            data[pol][m][mode][ep] = vals
    s1_laps = RUNS / "20261231-205952_lstm_tuning" / "base" / "eval_memory_laps.csv"
    if s1_laps.exists():
        with open(s1_laps, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m = r["map"].split("/")[-1]
                mode = r["mode"]
                ep = int(r["episode"])
                vals = [float(r[f"T{k}"]) if r[f"T{k}"] != "" else np.nan for k in range(1, 5)]
                data["base_s1"][m][mode][ep] = vals
    return data


def load_run_times():
    log = RUNS / "lstm_tuning_batch.log"
    out = {}
    if log.exists():
        for k, v in re.findall(r"--- DONE\s+lstm_tuning/(\S+)\s+\((\d+)s\)", log.read_text()):
            out["base_s0" if k == "base" else k] = int(v)
    return out


def load_metrics_curves():
    curves = {}
    for p in sorted(RUNS.glob("20261231-*_lstm_tuning/*/metrics.csv")):
        pol = p.parent.name
        if pol == "base":
            pol = "base_s1" if "205952" in str(p) else "base_s0"
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        def arr(col):
            return np.array([float(r[col]) if r.get(col) not in ("", "nan", "NaN", None) else np.nan for r in rows])
        curves[pol] = {
            "step_m": arr("env_step") / 1e6,
            "success": arr("success_rate"),
            "return": arr("return"),
            "ep_len": arr("ep_len"),
            "entropy": arr("entropy"),
            "sps": arr("sps"),
            "stage": arr("stage"),
        }
    return curves


def smooth(y, w=15):
    out = np.full_like(y, np.nan, dtype=np.float64)
    for i in range(len(y)):
        lo = max(0, i - w + 1)
        seg = y[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


def fig1_leaderboard(by_pol):
    items = sorted(by_pol.items(), key=lambda kv: float(kv[1]["AVERAGE"]["keep_comp"]))
    names = [k for k, _ in items]
    keep = [float(v["AVERAGE"]["keep_comp"]) for _, v in items]
    wipe = [float(v["AVERAGE"]["wipe_comp"]) for _, v in items]

    y = np.arange(len(names))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    b1 = ax.barh(y + h / 2, keep, h, label="Keep Memory (normal)", color="#2563eb")
    b2 = ax.barh(y - h / 2, wipe, h, label="Wipe Memory on Capture (control)", color="#94a3b8")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Average 4-Flag Completion Rate across 7 Held-Out / Dynamic / Procedural Maps")
    ax.set_title("LSTM Hyperparameter Sweep — Completion Rate: Keep vs Wipe-on-Capture", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    for i, (k, w) in enumerate(zip(keep, wipe)):
        d = k - w
        ax.text(max(k, w) + 0.012, i, f"{k:.2f}  ({d:+.2f})", va="center", fontsize=8.5, color="#1e293b")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_leaderboard_completion.png", dpi=150)
    plt.close(fig)


def fig2_training_curves(curves):
    order = ["steps_128", "ent_0005", "gae_098", "gamma_099", "base_s1", "hidden_128", "steps_512", "hidden_512", "vf_10", "base_s0"]
    palette = plt.cm.tab10(np.linspace(0, 1, len(order)))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    panels = [
        (axes[0, 0], "success", "Training Success Rate (4-flag completion)"),
        (axes[0, 1], "return", "Mean Episode Return (max 64.0)"),
        (axes[1, 0], "ep_len", "Mean Episode Length (steps, lower is faster)"),
        (axes[1, 1], "entropy", "Policy Entropy"),
    ]
    for ax, key, title in panels:
        for col, pol in zip(palette, order):
            if pol not in curves:
                continue
            d = curves[pol]
            y = smooth(d[key], w=20)
            lw = 2.4 if pol in ("steps_128", "ent_0005", "gae_098", "base_s1") else 1.3
            alpha = 0.95 if pol in ("steps_128", "ent_0005", "gae_098", "base_s1", "base_s0") else 0.70
            ls = "--" if pol == "base_s1" else "-"
            ax.plot(d["step_m"], y, label=pol, color=col, lw=lw, alpha=alpha, linestyle=ls)
        ax.set_title(title, fontweight="bold")
        if ax in axes[1]:
            ax.set_xlabel("Environment Steps (Millions)")
    axes[0, 1].legend(loc="lower right", fontsize=8, ncol=2, frameon=True)
    fig.suptitle("LSTM Tuning — Smoothed PPO Training Curves (80M target, max_range_m = 50 m)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_training_curves.png", dpi=150)
    plt.close(fig)


def fig3_heatmap(by_pol):
    items = sorted(by_pol.items(), key=lambda kv: float(kv[1]["AVERAGE"]["keep_comp"]), reverse=True)
    names = [k for k, _ in items]
    mat = np.array([[float(md[m]["keep_comp"]) for m in MAP_ORDER] for _, md in items])

    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(MAP_ORDER)))
    ax.set_xticklabels([MAP_SHORT[m] for m in MAP_ORDER], fontsize=9.5)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v >= 0.55 else "#0f172a", fontsize=9, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("4-Flag Completion Rate (keep memory)")
    ax.set_title("Per-Map Completion Heatmap (64 episodes/map, keep memory)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_map_heatmap.png", dpi=150)
    plt.close(fig)


def fig4_laps_and_memory(by_pol, laps):
    top = ["steps_128", "ent_0005", "gae_098", "gamma_099", "ent_002", "hidden_128"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: T1..T4 median lap times on procedural (keep)
    ax = axes[0]
    xs = np.arange(1, 5)
    for pol in top:
        meds = [float(by_pol[pol]["procedural"][f"keep_T{k}_med"]) for k in range(1, 5)]
        ax.plot(xs, meds, marker="o", lw=2.0, label=pol)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"T{k}" for k in xs])
    ax.set_ylabel("Median Lap Time (decision steps, 10 Hz)")
    ax.set_title("In-Episode Lap Times on Procedural Maps (Keep)", fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)

    # Right: Paired memory gain (wipe - keep) across top runs on procedural & s502 & overall
    ax = axes[1]
    maps_cmp = ["s105_eval_diamond", "s205_eval_scatter", "s405_eval_labyrinth", "s501_twin_gates", "s502_sliding_doors", "procedural"]
    short_m = ["s105", "s205", "s405", "s501", "s502", "proc"]
    x = np.arange(len(maps_cmp))
    w = 0.2
    for idx, pol in enumerate(["steps_128", "ent_0005", "gae_098", "gamma_099"]):
        vals = [float(by_pol[pol][m]["paired_gain_med_s"]) for m in maps_cmp]
        vals = [0.0 if not np.isfinite(v) else v for v in vals]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=pol)
    ax.axhline(0.0, color="#334155", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_m)
    ax.set_ylabel("Paired Gain: Wipe - Keep (seconds, >0 = memory helps)")
    ax.set_title("Causal Memory Gain on Matched Completed Laps", fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle("In-Episode Adaptation & Causal Memory Effects (Top LSTM Configs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_lap_times_and_memory.png", dpi=150)
    plt.close(fig)


def fig5_parameter_sweeps(by_pol):
    groups = [
        ("BPTT Window (num_steps) [CONFOUNDED*]", [("128\n(25ch)", "steps_128"), ("256 (s1)\n(13ch)", "base_s1"), ("512\n(7ch)", "steps_512")]),
        ("Discount (gamma) — fair", [("0.99", "gamma_099"), ("0.995 (s1)", "base_s1"), ("0.997", "gamma_0997")]),
        ("Memory Width (hidden) — fair", [("128", "hidden_128"), ("256 (s1)", "base_s1"), ("512", "hidden_512")]),
        ("GAE Lambda (gae_lambda) — fair", [("0.90", "gae_090"), ("0.95 (s1)", "base_s1"), ("0.98", "gae_098")]),
        ("Entropy (ent_coef) — fair", [("0.005", "ent_0005"), ("0.01 (s1)", "base_s1"), ("0.02", "ent_002")]),
        ("Critic Weight (vf_coef) — fair", [("0.5 (s1)", "base_s1"), ("1.0", "vf_10")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True)
    for ax, (title, pts) in zip(axes.flat, groups):
        labels = [l for l, _ in pts]
        vals = [float(by_pol[p]["AVERAGE"]["keep_comp"]) for _, p in pts]
        cols = ["#0f766e" if p == "base_s1" else "#2563eb" for _, p in pts]
        ax.bar(labels, vals, color=cols, width=0.55)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontweight="bold")
        if ax in axes[:, 0]:
            ax.set_ylabel("Avg 7-Map Completion")
    fig.suptitle("Single-Variable Parameter Ablations vs base_s1 (0.57)  [*num_steps had different chunks/stage]", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_parameter_sweeps.png", dpi=150)
    plt.close(fig)


def write_summary_md(by_pol, laps, times):
    lines = [
        "# LSTM Hyperparameter Sweep — Analysis Summary",
        "",
        "- **Runs analyzed:** 13 (`12` overnight `seed=0` runs + `base_s1` clean `seed=1` reference; `nav_1v0_proc`, `max_chunks_per_stage: 2`, `max_range_m: 50 m`)",
        "- **Eval protocol:** `scripts/eval_memory.py --map eval --episodes 64` (paired `keep` vs `wipe_on_cap`, median steps)",
        "- **Two important caveats:**",
        "  1. **`base_s0` (`20261231-063144`)** flatlined at `0.00` from chunk 1 (sparse-reward cold-start failure). **`base_s1` (`20261231-205952`, `seed=1`)** provides the clean `0.57` baseline reference.",
        "  2. **`num_steps` chunk-size confound:** Because `updates_per_chunk` was fixed at `50` and `max_chunks_per_stage: 2` counts *chunks* (not env steps), `steps_128` had `25` chunks (`15` chunks = `49M` steps on Stage 5 `procedural`), whereas `steps_512` had `7` chunks (stopped in Stage 3, `0` steps on Stages 4–5). All `T=256` sweeps (`gamma`, `hidden`, `gae_lambda`, `ent_coef`, `vf_coef`) are **100% fair** (`13 × 6.55M`).",
        "",
        "## Leaderboard & Paired Wilcoxon Significance (`wipe_T2+ - keep_T2+`)",
        "",
        "| Rank | Policy | Time | Avg `comp` | `w_comp` | `dComp` | Median `T1..T4` | Speedup | Paired Gain (s) | Paired `n` | Wilcoxon `p` | `proc` | `s405` | `s502` |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    items = sorted(by_pol.items(), key=lambda kv: float(kv[1]["AVERAGE"]["keep_comp"]), reverse=True)
    for rank, (pol, md) in enumerate(items, 1):
        avg = md["AVERAGE"]
        t_min = times.get(pol, 0) / 60
        # Collect ALL paired diffs across all 7 maps for Wilcoxon signed-rank test
        diffs = []
        for m in MAP_ORDER:
            for ep, kvals in laps[pol][m]["keep"].items():
                wvals = laps[pol][m]["wipe"].get(ep)
                if wvals is None:
                    continue
                for k in range(1, 4):
                    if np.isfinite(kvals[k]) and np.isfinite(wvals[k]):
                        diffs.append(wvals[k] - kvals[k])
        diffs = np.asarray(diffs, dtype=np.float64)
        nz = diffs[diffs != 0]
        if len(nz) >= 10:
            _, pval = stats.wilcoxon(nz)
            p_str = f"{pval:.2e}" if pval < 0.001 else f"{pval:.4f}"
        else:
            p_str = "n/a"
        med_all_diff = float(np.median(diffs)) * 0.1 if len(diffs) else float("nan")
        laps_str = "/".join(
            f"{float(avg[f'keep_T{k}_med']):.0f}" if avg[f"keep_T{k}_med"] not in ("", "nan", "NaN") else "-"
            for k in range(1, 5)
        )
        spd = float(avg["keep_speedup"])
        spd_s = f"{spd:.2f}×" if np.isfinite(spd) else "-"
        mg_s = f"{med_all_diff:+.2f}s" if np.isfinite(med_all_diff) else "-"
        lines.append(
            f"| {rank} | `{pol}` | {t_min:.0f}m | **{float(avg['keep_comp']):.2f}** | {float(avg['wipe_comp']):.2f} | "
            f"{float(avg['comp_gain']):+.2f} | `{laps_str}` | {spd_s} | {mg_s} | {len(diffs)} | `{p_str}` | "
            f"{float(md['procedural']['keep_comp']):.2f} | {float(md['s405_eval_labyrinth']['keep_comp']):.2f} | {float(md['s502_sliding_doors']['keep_comp']):.2f} |"
        )
    lines += [
        "",
        "## Generated Figures",
        "",
        "- `figures/01_leaderboard_completion.png` — Keep vs wipe-on-capture completion across all 12 runs",
        "- `figures/02_training_curves.png` — Smoothed PPO success, return, episode length, and entropy curves",
        "- `figures/03_map_heatmap.png` — Per-map completion heatmap (`12 policies × 7 eval maps`)",
        "- `figures/04_lap_times_and_memory.png` — In-episode `T1..T4` curves on `procedural` & paired causal memory gains",
        "- `figures/05_parameter_sweeps.png` — Single-variable ablation bar plots for every cognitive hyperparameter",
        "",
        "## Note on `10 m` vs `50 m` Ray Range",
        "",
        "Earlier baseline runs (`20261230-161418`, `20261230-214429`) trained at `65.5M` steps with `max_range_m: 10 m`. "
        "This overnight 12-run batch ran after commit `9d1f518` changed `configs/agent.yaml` to `max_range_m: 50 m`. "
        "Do **not** mix `10 m` and `50 m` numbers in the same ablation chart without labeling the ray range clearly.",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    by_pol = load_eval_summary()
    laps = load_laps()
    times = load_run_times()
    curves = load_metrics_curves()
    fig1_leaderboard(by_pol)
    fig2_training_curves(curves)
    fig3_heatmap(by_pol)
    fig4_laps_and_memory(by_pol, laps)
    fig5_parameter_sweeps(by_pol)
    write_summary_md(by_pol, laps, times)
    print(f"OK: generated 5 figures in {FIG_DIR} and {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
