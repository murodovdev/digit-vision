"""
model_loader.py  —  Load the trained model once and cache it.

WHY CACHE?
  Loading a Keras model from disk takes ~0.5–2 seconds.
  If we loaded it on every prediction request, the app would feel
  sluggish.  Instead we load it ONCE when the server starts and
  keep it in memory for the lifetime of the process.

  This pattern (load-once, reuse-many) is called a singleton or
  lazy loader and is standard practice in ML serving.
"""

import os
import tensorflow as tf
from tensorflow import keras

# Module-level variable — persists across function calls
_model = None


def get_model():
    """
    Return the loaded model, loading it from disk on the first call.

    Returns:
        keras.Model ready for inference.

    Raises:
        FileNotFoundError if no trained model exists yet.
    """
    global _model

    if _model is not None:
        return _model   # Already loaded — return immediately

    # Resolve path relative to this file's location
    base_dir   = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "..", "model", "checkpoints", "best_model.keras")
    model_path = os.path.normpath(model_path)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at: {model_path}\n"
            "Run  python model/train.py  first."
        )

    print(f"[model_loader] Loading model from {model_path} ...")
    _model = keras.models.load_model(model_path)
    print("[model_loader] Model loaded and cached.")

    return _model
