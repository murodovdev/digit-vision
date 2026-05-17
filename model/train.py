"""
train.py  —  Interactive training script.

YOU ARE IN CONTROL.
This script asks you for every hyperparameter before training starts,
explains what each one does, trains the model, and gives you a plain-English
commentary after every epoch so you can follow along.

Run from the project root:
    cd model
    python train.py
"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Add the model directory to the path so we can import cnn.py
sys.path.insert(0, os.path.dirname(__file__))
from cnn import build_model


# ─────────────────────────────────────────────────────────────
#  1. DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_mnist():
    """
    Load and preprocess MNIST.

    MNIST: 70,000 grayscale images of handwritten digits.
      60,000 → training set  (model learns from these)
      10,000 → test set      (model never sees these during training)

    Each image: 28×28 pixels, values 0–255 (brightness).
    Each label: integer 0–9 (the correct digit).
    """
    print("\n[1/4] Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize pixels from [0, 255] → [0.0, 1.0]
    # WHY: Large inputs → large activations → large gradients → unstable training.
    #   Keeping values small makes gradient descent behave predictably.
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    # Add channel dimension: (N, 28, 28) → (N, 28, 28, 1)
    # WHY: Conv2D expects (batch, height, width, channels).
    #   Grayscale has 1 channel; RGB would have 3.
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test,  -1)

    print(f"    Training samples : {x_train.shape[0]:,}")
    print(f"    Test samples     : {x_test.shape[0]:,}")
    print(f"    Image shape      : {x_train.shape[1:]}")
    print(f"    Pixel range      : [{x_train.min():.1f}, {x_train.max():.1f}]")

    return (x_train, y_train), (x_test, y_test)


# ─────────────────────────────────────────────────────────────
#  2. HYPERPARAMETER SELECTION (interactive)
# ─────────────────────────────────────────────────────────────

def ask_hyperparameters():
    """
    Ask you to set each training knob.
    Press Enter to accept the [default] shown in brackets.
    """
    print("\n" + "=" * 57)
    print("  HYPERPARAMETER CONFIGURATION")
    print("  Press Enter to accept the default value.")
    print("=" * 57)

    def prompt(label, default, cast=float):
        while True:
            try:
                raw = input(f"\n  {label} [{default}]: ").strip()
                return cast(raw) if raw else default
            except ValueError:
                print(f"    Invalid input — enter a {cast.__name__}.")

    # ── Learning rate ──────────────────────────────────────────
    print("""
  LEARNING RATE
  How big a step the optimizer takes after each batch.
    Too HIGH (>0.01) → loss bounces erratically, model diverges.
    Too LOW (<0.0001) → trains correctly but very slowly.
    0.001 is the Adam "safe default" — start here.""")
    lr = prompt("Learning rate", 0.001, float)

    # ── Epochs ─────────────────────────────────────────────────
    print("""
  EPOCHS
  One epoch = one full pass through all 60,000 training images.
    Too few  → underfitting (model hasn't learned enough).
    Too many → overfitting (model memorizes training data).
    EarlyStopping will stop automatically if val_loss stops improving.""")
    epochs = prompt("Epochs", 10, int)

    # ── Batch size ─────────────────────────────────────────────
    print("""
  BATCH SIZE
  Images processed before the weights are updated.
    Small (16-32)  → noisy gradient updates, sometimes better generalization.
    Large (128-256) → smooth gradients, needs more GPU memory.
    64 is a balanced default.""")
    batch_size = prompt("Batch size", 64, int)

    # ── Dropout ────────────────────────────────────────────────
    print("""
  DROPOUT RATE
  Fraction of neurons randomly disabled each training step.
    0.0 → no dropout (may overfit).
    0.5 → half the neurons dropped (strong regularization).
    Best range: 0.3–0.5.""")
    dropout = prompt("Dropout rate", 0.5, float)

    # ── Conv filters ───────────────────────────────────────────
    print("""
  CONV FILTERS
  Number of learned filters in each convolutional layer.
  More filters = more capacity to detect features, but slower training.
  Standard choices: 32 / 64 → 64 / 128.""")
    f1 = prompt("Conv layer 1 filters", 32, int)
    f2 = prompt("Conv layer 2 filters", 64, int)

    config = {
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout_rate": dropout,
        "conv_filters": [f1, f2],
    }

    print("\n" + "=" * 57)
    print("  YOUR CONFIGURATION")
    print("=" * 57)
    for k, v in config.items():
        print(f"    {k:<22}: {v}")
    print("=" * 57)

    go = input("\n  Start training with these settings? [Y/n]: ").strip().lower()
    if go == "n":
        print("  Restarting...\n")
        return ask_hyperparameters()

    return config


# ─────────────────────────────────────────────────────────────
#  3. EPOCH-BY-EPOCH MENTOR COMMENTARY
# ─────────────────────────────────────────────────────────────

class MentorCallback(keras.callbacks.Callback):
    """
    A Keras Callback fires at specific training events.
    This one gives you a plain-English explanation after every epoch.

    KEY CONCEPTS IT EXPLAINS:
      loss        — how wrong the predictions are (lower = better)
      accuracy    — fraction of correct predictions (higher = better)
      val_*       — the same metrics evaluated on the TEST set
                    (data the model has never seen during training)
      overfitting — when train accuracy >> val accuracy
    """

    def __init__(self, epochs_total):
        super().__init__()
        self.epochs_total = epochs_total
        self.val_loss_history = []
        self.best_val_acc = 0.0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ep       = epoch + 1
        loss     = logs.get("loss", 0)
        val_loss = logs.get("val_loss", 0)
        acc      = logs.get("accuracy", 0)
        val_acc  = logs.get("val_accuracy", 0)

        self.val_loss_history.append(val_loss)

        print(f"\n{'─' * 57}")
        print(f"  Epoch {ep}/{self.epochs_total} complete")
        print(f"  Train  →  loss: {loss:.4f}   accuracy: {acc*100:.2f}%")
        print(f"  Val    →  loss: {val_loss:.4f}   accuracy: {val_acc*100:.2f}%")

        gap = acc - val_acc

        if ep == 1:
            print(f"""
  What's happening:
  The model has made its FIRST weight updates. Early epochs typically
  show rapid improvement because even random weights can start learning
  obvious patterns like "digit 1 is mostly a vertical stroke".""")

        elif gap > 0.05:
            print(f"""
  ⚠  OVERFITTING SIGNAL
  Training accuracy ({acc:.2%}) is significantly higher than
  validation accuracy ({val_acc:.2%}) — gap of {gap:.2%}.
  The model is starting to memorize the training images instead
  of learning general patterns.
  Suggestions: increase dropout, reduce epochs, or reduce model size.""")

        elif len(self.val_loss_history) >= 2 and val_loss > self.val_loss_history[-2]:
            print(f"""
  NOTE: Validation loss ticked UP this epoch
  ({val_loss:.4f} > {self.val_loss_history[-2]:.4f}).
  One-epoch increases are normal noise. If this persists for 2-3
  epochs, it's an early overfitting sign. EarlyStopping is watching.""")

        else:
            print(f"""
  Looking good! The model is generalizing well.
  Train/Val gap: {gap:.2%}  — close values = healthy training.
  The model is learning features that work on images it has never seen.""")

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            print(f"  ★  New best val accuracy: {val_acc*100:.2f}% — weights saved.")

        print(f"{'─' * 57}")


# ─────────────────────────────────────────────────────────────
#  4. TRAINING
# ─────────────────────────────────────────────────────────────

def train(config, x_train, y_train, x_test, y_test):
    print("\n[2/4] Building model...")
    model = build_model(
        conv_filters=tuple(config["conv_filters"]),
        dropout_rate=config["dropout_rate"],
        learning_rate=config["learning_rate"],
    )
    model.summary()

    checkpoints_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    callbacks = [
        MentorCallback(config["epochs"]),

        # Save model weights whenever val_accuracy improves
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoints_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),

        # Stop training if val_loss doesn't improve for 3 consecutive epochs
        # restore_best_weights=True rewinds to the epoch with the best weights
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"\n[3/4] Training started ({config['epochs']} epochs max)...\n")
    start = time.time()

    history = model.fit(
        x_train, y_train,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = time.time() - start

    # ── Final evaluation ───────────────────────────────────────
    print(f"\n[4/4] Training complete in {elapsed:.1f}s")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n  Final test accuracy : {test_acc*100:.2f}%")
    print(f"  Final test loss     : {test_loss:.4f}")

    # Save final model alongside the best checkpoint
    final_path = os.path.join(checkpoints_dir, "final_model.keras")
    model.save(final_path)
    print(f"  Final model saved  → {final_path}")

    # Save training log for visualize.py
    log = {
        "config": config,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "final_test_accuracy": float(test_acc),
        "final_test_loss": float(test_loss),
        "training_seconds": round(elapsed, 1),
    }
    log_path = os.path.join(os.path.dirname(__file__), "training_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Training log saved → {log_path}")

    return model, history


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 57)
    print("  DIGITVISION — Interactive Training")
    print("=" * 57)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    config = ask_hyperparameters()
    model, history = train(config, x_train, y_train, x_test, y_test)

    print("\nDone!  Next steps:")
    print("  python visualize.py  → see accuracy/loss curves")
    print("  python evaluate.py   → see predictions + confusion matrix")
