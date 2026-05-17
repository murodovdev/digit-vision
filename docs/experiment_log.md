# DigitVision — Experiment Log

---

## Baseline (Run 1) ✅

| Setting | Value |
|---|---|
| Learning rate | 0.001 |
| Epochs | 10 |
| Batch size | 64 |
| Dropout | 0.5 |
| Filters | 32, 64 |

- Accuracy: **99.27%** · Loss: 0.0233 · Time: 169s · Epochs: 8
- Val accuracy exceeded train accuracy — perfectly regularized.
- 73 wrong out of 10,000.

---

## Experiment 1 — High learning rate ✅

| Setting | Value |
|---|---|
| Learning rate | **0.05** |
| Batch size | 64 |
| Dropout | 0.5 |

- Accuracy: **10.28%** · Loss: 2.3044 · Time: 82s · Epochs: 4
- Loss stuck at ln(10) = 2.3026 — mathematically equivalent to random guessing.
- Optimizer overshot the minimum on every update. Total failure.
- **Lesson:** Adam's safe zone is 0.0001–0.003. Above that: nothing learned.

---

## Experiment 2 — Zero dropout ✅

| Setting | Value |
|---|---|
| Learning rate | 0.001 |
| Batch size | 64 |
| Dropout | **0.0** |

- Accuracy: **98.94%** · Loss: 0.0303 · Time: 163s · Epochs: 8
- Train loss fell to 0.008 (near perfect) while val loss plateaued — scissors pattern.
- 106 errors vs baseline's 73 — 45% more failures just from removing dropout.
- **Lesson:** Higher training accuracy does not mean a better model. Always judge on data it never trained on.

---

## Experiment 3 — Tiny batch size ✅

| Setting | Value |
|---|---|
| Learning rate | 0.001 |
| Batch size | **8** |
| Dropout | 0.5 |

- Accuracy: **99.28%** · Loss: 0.0259 · Time: 621s · Epochs: 10
- Zigzagging val accuracy throughout — noisy gradients reset early stopping patience repeatedly.
- 3.7× slower than baseline for 0.01% accuracy difference (1 extra correct prediction).
- **Lesson:** Batch size trades update noise for speed. Smaller batch ≠ better accuracy. Batch 64 was optimal here.

---

## Final scorecard

| Run | Accuracy | Errors | Time | Verdict |
|---|---|---|---|---|
| Baseline (bs=64, do=0.5, lr=0.001) | **99.27%** | 73 | 169s | Best efficiency |
| High LR (lr=0.05) | 10.28% | 9,720 | 82s | Total failure |
| No dropout (do=0.0) | 98.94% | 106 | 163s | Overfit — 45% more errors |
| Tiny batch (bs=8) | 99.28% | 72 | 621s | Same result, 3.7× slower |

---
