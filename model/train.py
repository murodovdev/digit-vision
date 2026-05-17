"""
train.py  —  Interactive training script (restored to v1).

WHAT WE LEARNED FROM v2 AND v3:
  - Augmentation did not help MNIST (dataset already large enough).
  - BatchNorm changed the optimization landscape — old hyperparameters broke.
  - ReduceLROnPlateau reduced lr too aggressively → model froze.
  - Simple + well-tuned > complex + poorly-tuned. Always.

  The original v1 (no augmentation, no BatchNorm) achieved 99.27%.
  That is our production model.

Run from the model/ directory:
    python train.py
"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ── Reproducibility seed ──────────────────────────────────────
# Same seed = identical results every run:
#   same weight initialization, same batch order, same dropout masks.
# Change or remove SEED to get a different (possibly better) result.
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

sys.path.insert(0, os.path.dirname(__file__))
from cnn import build_model


# ─────────────────────────────────────────────────────────────
#  1. DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_mnist():
    print("\n[1/4] Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test,  -1)

    print(f"    Training samples : {x_train.shape[0]:,}")
    print(f"    Test samples     : {x_test.shape[0]:,}")
    print(f"    Image shape      : {x_train.shape[1:]}")
    print(f"    Pixel range      : [{x_train.min():.1f}, {x_train.max():.1f}]")

    return (x_train, y_train), (x_test, y_test)


# ─────────────────────────────────────────────────────────────
#  2. HYPERPARAMETER SELECTION
# ─────────────────────────────────────────────────────────────

def ask_hyperparameters():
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
                print(f"    Invalid — enter a {cast.__name__}.")

    print("""
  LEARNING RATE
  0.001 is Adam's proven default for this CNN on MNIST.
  Too high → overshoots. Too low → slow.""")
    lr = prompt("Learning rate", 0.001, float)

    print("""
  EPOCHS
  10 is enough — EarlyStopping will stop earlier if needed.""")
    epochs = prompt("Epochs", 10, int)

    print("""
  BATCH SIZE — 64 is the proven sweet spot.""")
    batch_size = prompt("Batch size", 64, int)

    print("""
  DROPOUT RATE
  0.5 gives strong regularization. Proven to prevent overfitting here.""")
    dropout = prompt("Dropout rate", 0.5, float)

    print("""
  CONV FILTERS — 32 and 64 is the standard proven configuration.""")
    f1 = prompt("Conv layer 1 filters", 32, int)
    f2 = prompt("Conv layer 2 filters", 64, int)

    config = {
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout_rate": dropout,
        "conv_filters": [f1, f2],
        "version": "v1-restored",
    }

    print("\n" + "=" * 57)
    print("  YOUR CONFIGURATION")
    print("=" * 57)
    for k, v in config.items():
        print(f"    {k:<22}: {v}")
    print("=" * 57)

    go = input("\n  Start training? [Y/n]: ").strip().lower()
    if go == "n":
        return ask_hyperparameters()
    return config


# ─────────────────────────────────────────────────────────────
#  3. EPOCH COMMENTARY CALLBACK
# ─────────────────────────────────────────────────────────────

class MentorCallback(keras.callbacks.Callback):

    def __init__(self, epochs_total):
        super().__init__()
        self.epochs_total   = epochs_total
        self.val_loss_history = []
        self.best_val_acc   = 0.0

    def on_epoch_end(self, epoch, logs=None):
        logs    = logs or {}
        ep      = epoch + 1
        loss    = logs.get("loss", 0)
        val_loss= logs.get("val_loss", 0)
        acc     = logs.get("accuracy", 0)
        val_acc = logs.get("val_accuracy", 0)

        self.val_loss_history.append(val_loss)

        print(f"\n{'─' * 57}")
        print(f"  Epoch {ep}/{self.epochs_total}")
        print(f"  Train  →  loss: {loss:.4f}   acc: {acc*100:.2f}%")
        print(f"  Val    →  loss: {val_loss:.4f}   acc: {val_acc*100:.2f}%")

        gap = acc - val_acc
        if ep == 1:
            print("  First updates done. Watch val_acc — it should climb fast.")
        elif gap > 0.05:
            print(f"  Overfitting: train {acc:.2%} >> val {val_acc:.2%} (gap {gap:.2%}).")
        elif len(self.val_loss_history) >= 2 and val_loss > self.val_loss_history[-2]:
            print("  Val loss ticked up — possible plateau approaching.")
        else:
            print(f"  Healthy. Train/Val gap: {gap:.2%}.")

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            print(f"  ★ New best val acc: {val_acc*100:.2f}% — checkpoint saved.")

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
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoints_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),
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
    print(f"\n[4/4] Done in {elapsed:.1f}s")

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n  Final test accuracy : {test_acc*100:.2f}%")
    print(f"  Final test loss     : {test_loss:.4f}")

    model.save(os.path.join(checkpoints_dir, "final_model.keras"))
    print(f"  Model saved → checkpoints/")

    log = {
        "config": config,
        "history": {k: [float(v) for v in vals]
                    for k, vals in history.history.items()},
        "final_test_accuracy": float(test_acc),
        "final_test_loss":     float(test_loss),
        "training_seconds":    round(elapsed, 1),
    }
    log_path = os.path.join(os.path.dirname(__file__), "training_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Log saved → training_log.json")

    return model, history


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 57)
    print("  DIGITVISION — Training (v1 restored)")
    print("=" * 57)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    config = ask_hyperparameters()
    model, history = train(config, x_train, y_train, x_test, y_test)

    print("\nDone!")
    print("  Restart backend/app.py to load the new model.")
