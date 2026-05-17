"""
cnn.py  —  CNN model architecture.

VERSION HISTORY:
  v1 (current) — original architecture, 99.27% test accuracy
  v2 (removed) — added BatchNorm, but required different hyperparameters.
                 Removed because v1 is simpler and performs better on MNIST.

KEY LESSON LEARNED:
  BatchNorm is powerful, but it changes the optimization landscape.
  When we added it, the old lr=0.001 and dropout=0.5 no longer worked
  the same way. We would have needed a full hyperparameter search.
  For MNIST + this CNN size, the simple architecture wins.
  Principle: never change architecture and hyperparameters at the same time.

ARCHITECTURE:
  Input (28×28×1)
    → Conv2D(32) + MaxPool    detect edges, strokes
    → Conv2D(64) + MaxPool    detect curves, loops
    → Flatten
    → Dense(128) + Dropout    learn combinations, prevent overfitting
    → Dense(10, softmax)      output probabilities for digits 0-9
"""

import tensorflow as tf
from tensorflow import keras


def build_model(
    input_shape=(28, 28, 1),
    num_classes=10,
    conv_filters=(32, 64),
    dropout_rate=0.5,
    learning_rate=0.001,
):
    """
    Build and compile the digit-recognition CNN.

    Args:
        input_shape:    (28, 28, 1) — don't change.
        num_classes:    10 for digits 0-9.
        conv_filters:   filters per conv layer. More = more capacity, slower.
        dropout_rate:   0.0 = no dropout, 0.5 = strong regularization.
        learning_rate:  0.001 is Adam's safe default for this architecture.

    Returns:
        Compiled keras.Sequential model.
    """

    model = keras.Sequential(name="DigitVision_CNN")

    model.add(keras.layers.Input(shape=input_shape))

    # ── CONV BLOCK 1 ──────────────────────────────────────────
    # 32 filters of size 3×3. Each learns one type of feature (edge, stroke).
    # ReLU: negative activations → 0. Adds non-linearity.
    # MaxPool: shrinks 28×28 → 14×14. Reduces computation, adds shift-invariance.
    model.add(keras.layers.Conv2D(
        filters=conv_filters[0],
        kernel_size=(3, 3),
        activation="relu",
        padding="same",
    ))
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # ── CONV BLOCK 2 ──────────────────────────────────────────
    # 64 filters. Deeper filters see larger receptive field — curves, loops.
    # MaxPool: 14×14 → 7×7.
    model.add(keras.layers.Conv2D(
        filters=conv_filters[1],
        kernel_size=(3, 3),
        activation="relu",
        padding="same",
    ))
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # ── FLATTEN ───────────────────────────────────────────────
    # (7, 7, 64) → (3136,). No parameters — just reshape.
    model.add(keras.layers.Flatten())

    # ── DENSE HEAD ────────────────────────────────────────────
    # Learn combinations of the detected features.
    model.add(keras.layers.Dense(128, activation="relu"))

    # Dropout: randomly silence 50% of neurons during training.
    # Prevents co-adaptation — forces each neuron to be independently useful.
    # Automatically disabled during inference.
    model.add(keras.layers.Dropout(dropout_rate))

    # ── OUTPUT ────────────────────────────────────────────────
    # 10 scores → softmax → probabilities summing to 1.0.
    # e.g. [0.01, 0.01, 0.95, ...] = "95% confident this is a 2"
    model.add(keras.layers.Dense(num_classes, activation="softmax"))

    # Adam: adaptive learning rate optimizer — standard for CNNs.
    # sparse_categorical_crossentropy: labels are integers (0-9), not one-hot.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
    print(f"\nTotal trainable parameters: {m.count_params():,}")
