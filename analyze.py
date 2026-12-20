"""Aggregate attack results into tables and figures.

Reads  results/attack_results.csv  (made by attack.py)
Writes results/summary_table.md      mean +- std over seeds, per setting
       results/residuals.md          does the gap alone explain leakage?
       figures/gap_vs_auc.png, figures/gap_vs_tpr.png, figures/test_acc_vs_gap.png
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(res, "attack_results.csv"))
os.makedirs("figures", exist_ok=True)

order = ["none", "weight_decay", "augmentation", "dropout", "label_smoothing", "early_stopping"]
colors = dict(zip(order, ["black", "tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple"]))
metrics = ["train_acc", "test_acc", "gap", "auc", "tpr_at_1fpr"]

# ---------------------------------------------------------- summary table
g = df.groupby(["reg", "strength"])[metrics]
mean, std, n = g.mean(), g.std(ddof=1).fillna(0), g.size()
rows = []
for (reg, s) in sorted(mean.index, key=lambda k: (order.index(k[0]), k[1])):
    cells = [f"{mean.loc[(reg, s), m]:.3f} ± {std.loc[(reg, s), m]:.3f}" for m in metrics]
    rows.append(f"| {reg} | {s:g} | {n[(reg, s)]} | " + " | ".join(cells) + " |")
header = ("| Regularizer | Strength | Seeds | Train acc | Test acc | Gap | Attack AUC | TPR @ 1% FPR |\n"
          "|---|---|---|---|---|---|---|---|\n")
open(os.path.join(res, "summary_table.md"), "w").write(header + "\n".join(rows) + "\n")
print(header + "\n".join(rows))

# ------------------------------------------------------------------ plots
def scatter(ycol, ylabel, fname):
    plt.figure(figsize=(6, 4.5))
    for reg in order:
        d = df[df.reg == reg]
        if d.empty:
            continue
        m = d.groupby("strength")[["gap", ycol]].mean()
        sd = d.groupby("strength")[["gap", ycol]].std(ddof=1).fillna(0)
        plt.errorbar(m.gap, m[ycol], xerr=sd.gap, yerr=sd[ycol], fmt="o-",
                     color=colors[reg], label=reg, capsize=2, alpha=0.85)
    plt.xlabel("generalization gap (train acc - test acc)")
    plt.ylabel(ylabel)
    plt.axhline(0.5, color="gray", ls=":", lw=0.8) if ycol == "auc" else None
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join("figures", fname), dpi=200); plt.close()

scatter("auc", "membership attack AUC", "gap_vs_auc.png")
scatter("tpr_at_1fpr", "attack TPR at 1% FPR", "gap_vs_tpr.png")
scatter("test_acc", "test accuracy", "test_acc_vs_gap.png")

# ------------------------------------------- does the gap explain leakage?
# Fit ONE line (attack metric ~ gap) over all runs. If the gap were sufficient,
# every regularizer should sit on that line (mean residual ~ 0). Systematic
# residuals mean the regularizer matters beyond the gap. Descriptive only.
lines = ["# Does the generalization gap alone explain leakage?\n"]
for ycol, name in [("auc", "AUC"), ("tpr_at_1fpr", "TPR @ 1% FPR")]:
    if df.gap.nunique() < 3:
        continue
    k, b = np.polyfit(df.gap, df[ycol], 1)
    df["resid"] = df[ycol] - (k * df.gap + b)
    r = np.corrcoef(df.gap, df[ycol])[0, 1]
    lines.append(f"## {name}: single fit {ycol} = {k:.3f} * gap + {b:.3f}  (Pearson r = {r:.3f})\n")
    lines.append("| Regularizer | mean residual | std of per-run residuals | runs |\n|---|---|---|---|")
    for reg in order:
        d = df[df.reg == reg]
        if len(d):
            lines.append(f"| {reg} | {d.resid.mean():+.4f} | {d.resid.std(ddof=1) if len(d) > 1 else 0:.4f} | {len(d)} |")
    lines.append("\nResiduals clearly larger than the per-run std suggest that "
                 "the regularizer changes leakage beyond what the gap predicts.\n")
open(os.path.join(res, "residuals.md"), "w").write("\n".join(lines))
print("\n".join(lines))
print("figures written to figures/")
