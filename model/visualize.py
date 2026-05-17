"""
visualize.py  —  Plot training curves after training.

Run from the model/ directory:
    python visualize.py

WHY VISUALIZE TRAINING?
  Raw numbers (loss: 0.0432) don't reveal much on their own.
  A graph shows you the SHAPE of learning:
    - Did loss drop smoothly or erratically?  (learning rate too high?)
    - Did val accuracy plateau early?          (underfitting?)
    - Does val accuracy diverge from train?   (overfitting?)
  These shapes are how experienced ML engineers diagnose problems.
"""

import json
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def plot_training(log_path=None):
    if log_path is None:
        # Default: look in the same directory as this script
        log_path = os.path.join(os.path.dirname(__file__), "training_log.json")

    if not os.path.exists(log_path):
        print(f"No training log found at: {log_path}")
        print("Run  python train.py  first.")
        sys.exit(1)

    with open(log_path) as f:
        log = json.load(f)

    h      = log["history"]
    cfg    = log["config"]
    epochs = list(range(1, len(h["loss"]) + 1))

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(
        f"DigitVision Training Results\n"
        f"lr={cfg['learning_rate']}  batch={cfg['batch_size']}  "
        f"dropout={cfg['dropout_rate']}  filters={cfg['conv_filters']}",
        fontsize=11,
    )

    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

    # ── Accuracy ──────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(epochs, h["accuracy"],     "b-o", ms=4, label="Train accuracy")
    ax1.plot(epochs, h["val_accuracy"], "r-o", ms=4, label="Val accuracy")
    ax1.fill_between(
        epochs, h["accuracy"], h["val_accuracy"],
        alpha=0.1, color="orange", label="Generalization gap",
    )
    ax1.set_title("Accuracy over epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim([0, 1.05])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Loss ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(epochs, h["loss"],     "b-o", ms=4, label="Train loss")
    ax2.plot(epochs, h["val_loss"], "r-o", ms=4, label="Val loss")
    ax2.set_title("Loss over epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Mark the best val loss epoch
    best_epoch = h["val_loss"].index(min(h["val_loss"])) + 1
    best_loss  = min(h["val_loss"])
    ax2.annotate(
        f"Best: {best_loss:.4f}\n(epoch {best_epoch})",
        xy=(best_epoch, best_loss),
        xytext=(best_epoch + 0.4, best_loss + 0.03),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red", fontsize=9,
    )

    final_acc = log.get("final_test_accuracy", 0)
    fig.text(
        0.5, 0.01,
        f"Final test accuracy: {final_acc*100:.2f}%   |   "
        f"Training time: {log.get('training_seconds', 0):.1f}s",
        ha="center", fontsize=10, color="green",
    )

    out = os.path.join(os.path.dirname(__file__), "training_results.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Graph saved → {out}")
    plt.show()


if __name__ == "__main__":
    plot_training()
