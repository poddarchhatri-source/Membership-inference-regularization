# Does the generalization gap explain membership leakage?

A small-scale study of how different regularizers affect privacy leakage in neural networks.

**Research question.** At a fixed train-test generalization gap, does the amount of
membership information leaked by a trained network depend on *which regularizer*
produced that gap?

**Status:** preliminary study, built for an application to the ETH Zurich Student Summer
Research Fellowship in Computer Science 2027.

## Summary of findings

> **TODO after running the experiments (3-4 lines, honest, with caveats).**
> Example: "Across 6 regularizers and 3 seeds, the attack AUC was largely
> determined by the gap / differed by up to X points at matched gaps. The effect is
> small compared to seed variation for ... . Results come from one small model and one
> dataset and should be seen as preliminary."

## Setup

| Item | Choice |
|---|---|
| Data | CIFAR-10. 5,000 random training images = *members*; 5,000 other training images never used = *non-members*; standard 10,000-image test set for test accuracy |
| Model | Small ResNet, ~0.7M parameters (`train.py`) |
| Training | SGD + Nesterov momentum, one-cycle LR schedule, 60 epochs, batch size 128 |
| Regularizers | none, weight decay, data augmentation, dropout, label smoothing, early stopping (`configs/sweep.json`) |
| Attack | Loss-threshold membership inference (Yeom et al., 2018) in `attack.py` |
| Metrics | Attack AUC; true-positive rate at 1% (and 0.1%) false-positive rate (Carlini et al., 2022) |
| Repetitions | 3 seeds per setting (seed changes the data split and the initialization) |

The generalization gap is `train accuracy - test accuracy`, measured on clean
(un-augmented) images. Losses for the attack are also computed on clean images with
plain cross-entropy, so all models are attacked in the same way.

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py            # full sweep, about 1-2 hours on a free Colab T4 GPU
python attack.py             # -> results/attack_results.csv
python analyze.py            # -> results/summary_table.md, results/residuals.md, figures/*.png
```

First check that everything runs (about 10 minutes): `python run_all.py --quick`.
A one-click version is in `notebooks/run_on_colab.ipynb`.
CIFAR-10 downloads automatically. Pipeline smoke test without a download:
`python run_all.py --config configs/smoke.json --out /tmp/smoke --fake_data`.

## Results

![gap vs AUC](figures/gap_vs_auc.png)
![gap vs TPR at 1% FPR](figures/gap_vs_tpr.png)

Full table: [`results/summary_table.md`](results/summary_table.md).
Gap-only test: [`results/residuals.md`](results/residuals.md).
Raw per-run numbers: [`results/attack_results.csv`](results/attack_results.csv).

> **TODO:** paste the main numbers and 2-3 sentences of interpretation.

## Limitations

- One dataset (a CIFAR-10 subset) and one small architecture; results may not transfer.
- Only a simple loss-threshold attack. Stronger attacks (e.g. the likelihood-ratio
  attack of Carlini et al.) might reveal differences that this one misses.
- 3 seeds per setting; small differences may not be statistically reliable.
- Different regularizers cannot be matched to *exactly* the same gap, so the
  analysis compares them along a gap-vs-leakage curve (`analyze.py`), which is
  descriptive and not a formal significance test.
- Regularizer strengths were chosen by hand, not tuned for equal test accuracy.

## Repository layout

```
train.py      trains one model, saves per-example losses
attack.py     loss-threshold membership inference -> attack_results.csv
analyze.py    tables, plots and the "does the gap explain leakage" check
run_all.py    runs the whole sweep
configs/      sweep definition (sweep.json) and smoke test (smoke.json)
results/      raw results (CSV, markdown tables)
figures/      plots
notebooks/    one-click Colab notebook
report/       notes on writing the research note (report.pdf goes in the repo root)
```

## References

1. Shokri, Stronati, Song, Shmatikov. *Membership Inference Attacks Against Machine Learning Models.* IEEE S&P 2017.
2. Yeom, Giacomelli, Fredrikson, Jha. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.* IEEE CSF 2018.
3. Carlini, Chien, Nasr, Song, Terzis, Tramèr. *Membership Inference Attacks From First Principles.* IEEE S&P 2022.
4. Sablayrolles, Douze, Schmid, Ollivier, Jégou. *White-box vs Black-box: Bayes Optimal Strategies for Membership Inference.* ICML 2019.

## Author

[Your name] · [university, degree, year] · [email]
