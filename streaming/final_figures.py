"""Figures for the mBERT final report (run after final_report.py).

  python streaming/final_figures.py

fig_switch_loss.png      switch CE: dual-head vs switch-only (train smoothed, val points)
fig_duration_loss.png    duration CE: dual-head vs duration-only
fig_pair_f1_models.png   per-pair switch F1, XLM-R dual-head vs mBERT dual-head
fig_single_task.png      single-task controls, multitask minus single-task (pp), val and test
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results/phase2")
OUT = R / "final/figures"
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def loss_fig(col, valcol, other_dir, other_name, title, fname):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for d, name, c in ((R / "mbert", "dual-head", ORANGE), (R / "single_task" / other_dir, other_name, BLUE)):
        tr, va = pd.read_csv(d / "train_log.csv"), pd.read_csv(d / "val_log.csv")
        ax.plot(tr.step, tr[col].rolling(25, min_periods=1).mean(), color=c, lw=2, label=f"{name} train (smoothed)")
        ax.plot(va.step, va[valcol], color=c, lw=0, marker="o", ms=8, mec="white", mew=2, label=f"{name} val")
    ax.set_xlabel("optimizer step (14,460 per epoch)")
    ax.set_ylabel("cross-entropy")
    ax.set_title(title, loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loss_fig("loss_switch", "val_loss_switch", "mbert_switch", "switch-only",
             "mBERT switch loss", "fig_switch_loss.png")
    loss_fig("loss_duration", "val_loss_duration", "mbert_duration", "duration-only",
             "mBERT duration loss (true-switch positions only)", "fig_duration_loss.png")

    pp = pd.read_csv(R / "final/per_pair_f1.csv", index_col=0) * 100
    pp = pp.sort_values("mBERT dual-head")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = range(len(pp))
    h = 0.38
    ax.barh([i + h / 2 + 0.01 for i in y], pp["XLM-R dual-head"], h, color=BLUE, label="XLM-R dual-head")
    ax.barh([i - h / 2 - 0.01 for i in y], pp["mBERT dual-head"], h, color=ORANGE, label="mBERT dual-head")
    ax.set_yticks(list(y), [p.replace("-English", "") for p in pp.index])
    ax.set_xlabel("switch F1 (%) on the test split, threshold 0.5")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    for i, (a, b) in enumerate(zip(pp["XLM-R dual-head"], pp["mBERT dual-head"])):
        ax.text(max(a, b) + 1, i, f"{b - a:+.2f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_title("Per-pair switch F1 (label = mBERT − XLM-R, pp)", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pair_f1_models.png", dpi=160)
    plt.close(fig)

    A = json.load(open(R / "final/metrics_all.json"))["metrics"]
    rows = []
    for split in ("val", "test"):
        ms, ss = A[f"multi_switch_selected/{split}"]["switch"], A[f"switch_only/{split}"]["switch"]
        md, sd = A[f"dual_head/{split}"]["duration"], A[f"duration_only/{split}"]["duration"]
        rows += [(split, "switch F1", ms["anticipatory_f1"] - ss["anticipatory_f1"]),
                 (split, "switch acc.", ms["switch_accuracy"] - ss["switch_accuracy"]),
                 (split, "duration acc.", md["duration_accuracy"] - sd["duration_accuracy"]),
                 (split, "duration macro-F1", md["duration_macro_f1"] - sd["duration_macro_f1"])]
    df = pd.DataFrame(rows, columns=["split", "metric", "diff"])
    fig, ax = plt.subplots(figsize=(8, 4))
    metrics = list(dict.fromkeys(df.metric))
    for k, (split, c) in enumerate((("val", BLUE), ("test", ORANGE))):
        v = df[df.split == split]["diff"].values * 100
        xs = [i + (k - 0.5) * 0.38 for i in range(len(metrics))]
        ax.bar(xs, v, 0.36, color=c, label=split)
        for x, val in zip(xs, v):
            ax.text(x, val + (0.05 if val >= 0 else -0.05), f"{val:+.2f}", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=8.5, color=TEXT)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylabel("multitask − single-task (pp)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-1.6, 0.8)
    ax.set_title("mBERT single-task controls (task-matched checkpoint selection)", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_single_task.png", dpi=160)
    plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
