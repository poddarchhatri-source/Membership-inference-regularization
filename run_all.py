"""Run the whole sweep in configs/sweep.json (skips runs already finished).

    python run_all.py                 # full sweep (~1-2 h on a Colab T4)
    python run_all.py --quick         # 1 seed, fewer epochs, for a first check
"""
import argparse, json, os, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/sweep.json")
p.add_argument("--out", default="results")
p.add_argument("--quick", action="store_true")
p.add_argument("--fake_data", action="store_true")
a = p.parse_args()

cfg = json.load(open(a.config))
seeds = cfg["seeds"][:1] if a.quick else cfg["seeds"]
epochs = 20 if a.quick else cfg["base_epochs"]

for seed in seeds:
    for reg, strengths in cfg["regularizers"].items():
        for s in strengths:
            if a.quick and reg == "early_stopping":
                s = min(s, epochs)
            tag = f"{reg}_{float(s):g}_seed{seed}"
            if os.path.exists(os.path.join(a.out, "losses", tag + ".json")):
                print("skip", tag); continue
            cmd = [sys.executable, "train.py", "--reg", reg, "--strength", str(s),
                   "--seed", str(seed), "--n_train", str(cfg["n_train"]),
                   "--base_epochs", str(epochs), "--out", a.out]
            if a.fake_data:
                cmd.append("--fake_data")
            print(">>", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
