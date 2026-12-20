# Does the generalization gap alone explain leakage?

## AUC: single fit auc = 1.056 * gap + 0.462  (Pearson r = 0.920)

| Regularizer | mean residual | std of per-run residuals | runs |
|---|---|---|---|
| none | -0.0374 | 0.0169 | 3 |
| weight_decay | -0.0024 | 0.0427 | 12 |
| augmentation | -0.0371 | 0.0176 | 9 |
| dropout | -0.0226 | 0.0335 | 9 |
| label_smoothing | +0.0726 | 0.0344 | 9 |
| early_stopping | +0.0028 | 0.0459 | 9 |

Residuals clearly larger than the per-run std suggest that the regularizer changes leakage beyond what the gap predicts.

## TPR @ 1% FPR: single fit tpr_at_1fpr = 0.000 * gap + 0.012  (Pearson r = 0.012)

| Regularizer | mean residual | std of per-run residuals | runs |
|---|---|---|---|
| none | +0.0008 | 0.0025 | 3 |
| weight_decay | +0.0020 | 0.0020 | 12 |
| augmentation | +0.0003 | 0.0017 | 9 |
| dropout | +0.0016 | 0.0018 | 9 |
| label_smoothing | -0.0052 | 0.0025 | 9 |
| early_stopping | +0.0003 | 0.0030 | 9 |

Residuals clearly larger than the per-run std suggest that the regularizer changes leakage beyond what the gap predicts.
