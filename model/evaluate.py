"""
evaluate.py  —  Evaluate the trained model and visualize predictions.

Run from the model/ directory after training:
    python evaluate.py

WHAT YOU'LL SEE:
  1. Overall test accuracy and loss
  2. A grid of sample predictions (green title = correct, red = wrong)
  3. A confusion matrix — which digits get confused with which

WHY A CONFUSION MATRIX?
  Accuracy alone hides important information.
  A confusion matrix shows you EXACTLY which pairs of digits the model
  struggles with — e.g., 4s mistaken for 9s, or 3s for 8s.
  This tells you where to collect more training data or tweak the model.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(__file__))


def load_model_and_data():
    model_path = os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.keras")
    if not os.path.exists(model_path):
        print(f"No model found at: {model_path}")
        print("Run  python train.py  first.")
        sys.exit(1)

    print(f"Loading model from {model_path} ...")
    model = keras.models.load_model(model_path)

    print("Loading MNIST test set ...")
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    x_test = np.expand_dims(x_test, -1)

    return model, x_test, y_test


def show_predictions(model, x_test, y_test, n=20):
    """Random sample grid: green = correct, red = wrong."""
    idx     = np.random.choice(len(x_test), n, replace=False)
    images  = x_test[idx]
    labels  = y_test[idx]
    preds   = model.predict(images, verbose=0)   # shape (n, 10)
    classes = np.argmax(preds, axis=1)
    confs   = np.max(preds, axis=1)

    cols = 5
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 2.8))
    fig.suptitle("Predictions on MNIST Test Samples", fontsize=13)

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ok    = classes[i] == labels[i]
        color = "green" if ok else "red"
        ax.set_title(
            f"Pred: {classes[i]}  ({confs[i]*100:.0f}%)\nTrue: {labels[i]}",
            color=color, fontsize=9,
        )
        ax.axis("off")

    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "predictions_sample.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Prediction grid saved → {out}")
    plt.show()


def show_confusion_matrix(model, x_test, y_test):
    """Normalized confusion matrix with top mistake pairs listed."""
    preds   = model.predict(x_test, verbose=0)
    classes = np.argmax(preds, axis=1)

    cm      = tf.math.confusion_matrix(y_test, classes).numpy()
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Fraction of true label")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (normalized)\nDiagonal = correct predictions")

    for r in range(10):
        for c in range(10):
            col = "white" if cm_norm[r, c] > 0.5 else "black"
            ax.text(c, r, f"{cm_norm[r, c]:.2f}",
                    ha="center", va="center", fontsize=8, color=col)

    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "confusion_matrix.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Confusion matrix saved → {out}")
    plt.show()

    # Print the top 5 most common mistakes
    cm_copy = cm_norm.copy()
    np.fill_diagonal(cm_copy, 0)
    top = np.unravel_index(np.argsort(cm_copy.ravel())[-5:], cm_copy.shape)
    print("\nTop mistake pairs (true digit → predicted as):")
    for r, c in zip(reversed(top[0]), reversed(top[1])):
        print(f"  {r} mistaken for {c}  in {cm_copy[r, c]*100:.1f}% of cases")


if __name__ == "__main__":
    model, x_test, y_test = load_model_and_data()

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy : {acc*100:.2f}%")
    print(f"Test loss     : {loss:.4f}\n")

    show_predictions(model, x_test, y_test, n=20)
    show_confusion_matrix(model, x_test, y_test)
