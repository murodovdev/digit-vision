"""
app.py  —  Flask web server and API routes.

WHY FLASK?
  Flask is a lightweight Python web framework.  It maps URLs to Python
  functions.  When the browser sends POST /predict, Flask calls our
  predict function and sends back JSON.

  This is the entire "backend" layer — it handles HTTP but knows
  nothing about how the AI works internally.

Run from the project root:
    python backend/app.py
"""

import os
import sys
from flask import Flask, request, jsonify
from flask_cors import CORS

# Make sure backend/ imports work from any working directory
sys.path.insert(0, os.path.dirname(__file__))
from predict import predict_digit
from model_loader import get_model

app = Flask(__name__)

# CORS: allow the frontend (a local HTML file, origin = null or file://)
# to send requests to this server.
# In production you would restrict this to your actual domain.
CORS(app, resources={r"/api/*": {"origins": "*"}})


# ── ROUTES ────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """
    Simple health-check endpoint.
    Useful for confirming the server is running before the frontend loads.
    """
    return jsonify({"status": "ok", "message": "DigitVision API is running"})


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Accepts a JSON body with:
        { "image": "<base64 data URL>" }

    Returns:
        {
            "predicted_digit": 7,
            "confidence": 0.9821,
            "probabilities": [0.0, 0.001, ..., 0.9821, ...]
        }

    HTTP status codes:
        200 — success
        400 — bad request (missing image field)
        500 — server error (model not loaded, preprocessing failed, etc.)
    """
    data = request.get_json(silent=True)

    if not data or "image" not in data:
        return jsonify({"error": "Request body must contain an 'image' field."}), 400

    try:
        result = predict_digit(data["image"])
        return jsonify(result), 200

    except FileNotFoundError as e:
        # Model not trained yet
        return jsonify({"error": str(e)}), 500

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ── STARTUP ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  DigitVision Backend")
    print("=" * 50)

    # Pre-load the model at startup so the first request isn't slow
    try:
        get_model()
        print("  Model loaded successfully.")
    except FileNotFoundError as e:
        print(f"  WARNING: {e}")
        print("  The /api/predict endpoint will return 500 until you train the model.")

    print("\n  Server running at http://localhost:5000")
    print("  Press Ctrl+C to stop.\n")

    app.run(host="0.0.0.0", port=5000, debug=False)
