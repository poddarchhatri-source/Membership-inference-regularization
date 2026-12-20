"""Loss-threshold membership inference attack (Yeom et al., 2018).

Score of an example = -loss: lower loss => more likely a training member.
Reads results/losses/*.npz + *.json written by train.py and writes
results/attack_results.csv with one row per trained model:
  - auc            : AUC over all thresholds
  - tpr_at_1fpr    : true-positive rate at 1% false-positive rate
  - tpr_at_01fpr   : true-positive rate at 0.1% false-positive rate
  - yeom_advantage : TPR - FPR using the mean member loss as threshold (Yeom et al.)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at_fpr(fpr, tpr, target):
    return float(np.interp(target, fpr, tpr))


def attack(member_loss, nonmember_loss):
    y = np.r_[np.ones(len(member_loss)), np.zeros(len(nonmember_loss))]
    s = -np.r_[member_loss, nonmember_loss]
    auc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    thr = member_loss.mean()
    adv = (member_loss <= thr).mean() - (nonmember_loss <= thr).mean()
    return dict(auc=auc, tpr_at_1fpr=tpr_at_fpr(fpr, tpr, 0.01),
                tpr_at_01fpr=tpr_at_fpr(fpr, tpr, 0.001), yeom_advantage=adv)


def main(res_dir="results"):
    rows = []
    for jf in sorted(glob.glob(os.path.join(res_dir, "losses", "*.json"))):
        meta = json.load(open(jf))
        d = np.load(jf.replace(".json", ".npz"))
        rows.append({**meta, **attack(d["member_loss"], d["nonmember_loss"])})
    if not rows:
        sys.exit("No runs found. Run train.py / run_all.py first.")
    df = pd.DataFrame(rows)
    out = os.path.join(res_dir, "attack_results.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} runs)")
    print(df.groupby(["reg", "strength"])[["gap", "test_acc", "auc", "tpr_at_1fpr"]]
          .mean().round(3))


if __name__ == "__main__":
    main(*sys.argv[1:])
