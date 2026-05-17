"""
cnn.py  —  CNN model architecture definition.

WHY THIS FILE EXISTS SEPARATELY:
  Keeping the architecture in its own file means train.py, evaluate.py,
  and the backend can all import the same definition without duplicating code.
  If you want to change the network, you change it in ONE place.

WHAT IS A CNN?
  A Convolutional Neural Network processes images by sliding small learned
  filters across them, detecting local features (edges, curves, loops) at
  multiple scales — just like how your own visual cortex works.

  Unlike a regular Dense network that flattens all pixels and loses spatial
  relationships, a CNN preserves the 2D structure of the image throughout
  the early layers.
"""

import tensorflow as tf
from tensorflow import keras


def build_model(
    input_shape=(28, 28, 1),   # MNIST: 28×28 pixels, 1 grayscale channel
    num_classes=10,             # Digits 0–9
    conv_filters=(32, 64),      # Filters per conv layer  ← YOU can experiment with this
    dropout_rate=0.5,           # Fraction of neurons dropped during training
    learning_rate=0.001,        # Step size for the Adam optimizer
):
    """
    Build and compile the digit-recognition CNN.

    ARCHITECTURE OVERVIEW:
      Input (28×28×1)
        → Conv2D + MaxPool     detect simple features (edges, strokes)
        → Conv2D + MaxPool     detect complex features (curves, loops)
        → Flatten              reshape 3-D feature maps into a 1-D vector
        → Dense + Dropout      learn combinations; regularize against overfitting
        → Dense (softmax)      output 10 class probabilities

    ARGS:
      input_shape    — don't change unless you resize the input images.
      num_classes    — 10 for digits 0-9.
      conv_filters   — tuple of ints, one per conv layer.
                       More filters = more capacity = slower training.
      dropout_rate   — 0.0 means no dropout; 0.5 is a solid default.
                       Too high and the model can't learn at all.
      learning_rate  — 0.001 is the Adam "safe default".
                       Too high → loss oscillates; too low → very slow.

    RETURNS:
      A compiled keras.Sequential model ready to call .fit() on.
    """

    model = keras.Sequential(name="DigitVision_CNN")

    # ── INPUT ──────────────────────────────────────────────────────────────
    model.add(keras.layers.Input(shape=input_shape))

    # ── CONV BLOCK 1 ───────────────────────────────────────────────────────
    # Conv2D learns conv_filters[0] different 3×3 filters.
    # Each filter slides across the image and produces one "feature map".
    # ReLU: any negative activation → 0.  Introduces non-linearity.
    #   Without non-linearity, stacking layers is mathematically equivalent
    #   to a single linear transformation — it adds zero expressive power.
    model.add(keras.layers.Conv2D(
        filters=conv_filters[0],
        kernel_size=(3, 3),
        activation="relu",
        padding="same",   # output same spatial size as input
    ))

    # MaxPooling2D shrinks each feature map by 2× in both dimensions.
    # Takes the MAX value from each 2×2 patch.
    # WHY: reduces computation AND makes the model slightly shift-invariant
    #   (it no longer cares exactly WHERE a feature appears, just THAT it does).
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # ── CONV BLOCK 2 ───────────────────────────────────────────────────────
    # After the first pool the "image" is 14×14.
    # These deeper filters now effectively see a larger receptive field
    # of the original image, learning higher-level shapes.
    model.add(keras.layers.Conv2D(
        filters=conv_filters[1],
        kernel_size=(3, 3),
        activation="relu",
        padding="same",
    ))
    model.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))
    # Feature maps are now 7×7.

    # ── FLATTEN ────────────────────────────────────────────────────────────
    # Reshape (7, 7, conv_filters[1]) → (7 * 7 * conv_filters[1],)
    # No learnable parameters here — just a reshape operation.
    model.add(keras.layers.Flatten())

    # ── DENSE HEAD ─────────────────────────────────────────────────────────
    # This layer learns COMBINATIONS of the features detected above.
    model.add(keras.layers.Dense(128, activation="relu"))

    # Dropout: during TRAINING randomly set dropout_rate fraction of
    # activations to 0.  Forces the network not to rely on any single neuron.
    # During INFERENCE (prediction) dropout is automatically disabled.
    model.add(keras.layers.Dropout(dropout_rate))

    # ── OUTPUT ─────────────────────────────────────────────────────────────
    # 10 neurons — one per digit class.
    # Softmax converts raw scores into probabilities that sum to exactly 1.0
    # e.g. [0.01, 0.02, 0.91, 0.02, ...] → "91% confident this is a 2"
    model.add(keras.layers.Dense(num_classes, activation="softmax"))

    # ── COMPILE ────────────────────────────────────────────────────────────
    # Adam optimizer: adapts the learning rate per-parameter automatically.
    #   It's the standard choice for most deep learning tasks.
    # sparse_categorical_crossentropy: measures how wrong the probability
    #   distribution is. 'sparse' means labels are integers (0-9),
    #   not one-hot vectors ([0,0,1,0,...]).
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# Run this file directly to inspect the architecture:
#   python model/cnn.py
if __name__ == "__main__":
    m = build_model()
    m.summary()
    print(f"\nTotal trainable parameters: {m.count_params():,}")
