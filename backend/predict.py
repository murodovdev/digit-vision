"""
predict.py  —  Run one prediction and return structured results.

WHY SEPARATE FROM app.py?
  app.py handles HTTP concerns (routes, request parsing, error codes).
  predict.py handles AI concerns (running the model, formatting outputs).
  Keeping them separate means you can test predict.py without starting
  a web server, and swap Flask for FastAPI without touching the AI code.
"""

import numpy as np
from model_loader import get_model
from preprocess import preprocess


def predict_digit(image_data: str) -> dict:
    """
    Run the full prediction pipeline on a single canvas image.

    Args:
        image_data: Base64-encoded PNG data URL from the browser canvas.

    Returns:
        dict with keys:
          predicted_digit  — int 0-9, the most confident prediction
          confidence       — float 0-1, probability of the predicted digit
          probabilities    — list of 10 floats, one probability per digit
    """
    # 1. Preprocess: canvas PNG → (1, 28, 28, 1) float32 tensor
    tensor = preprocess(image_data)

    # 2. Inference: model returns shape (1, 10) — probabilities per class
    model = get_model()
    predictions = model.predict(tensor, verbose=0)  # shape: (1, 10)
    probs = predictions[0]                           # shape: (10,)

    # 3. Pick the digit with the highest probability
    predicted_digit = int(np.argmax(probs))
    confidence      = float(probs[predicted_digit])

    return {
        "predicted_digit": predicted_digit,
        "confidence":       round(confidence, 4),
        "probabilities":    [round(float(p), 4) for p in probs],
    }
