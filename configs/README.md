`sweep.json` defines every run: regularizer name -> list of strengths.

| regularizer      | meaning of "strength"                                              |
|------------------|--------------------------------------------------------------------|
| none             | unused (baseline: no regularization, weight decay 0)               |
| weight_decay     | L2 coefficient in SGD                                              |
| augmentation     | 1 = random flip, 2 = flip + random crop, 3 = flip + crop + erasing |
| dropout          | dropout probability before the classifier                          |
| label_smoothing  | label smoothing factor                                             |
| early_stopping   | stop after this many epochs (schedule is still planned for 60)     |
