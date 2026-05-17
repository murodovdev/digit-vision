"""
preprocess.py  —  Transform a raw canvas image into a model-ready tensor.

WHY THIS FILE EXISTS:
  The model was trained on MNIST images:
    - 28×28 pixels
    - Grayscale
    - White digit on BLACK background
    - Pixel values in [0.0, 1.0]

  The user draws on a canvas:
    - 280×280 pixels (our canvas size)
    - PNG with solid black background + white stroke
    - RGBA color mode

  This file bridges that gap. The backend calls preprocess() and gets
  back a tensor the model can consume directly.

COLOR FORMAT NOTE:
  canvas.js explicitly fills the canvas black before every draw and clear.
  So toDataURL() exports: black background (R=0,G=0,B=0) + white stroke (R=255).
  After grayscale conversion this is already WHITE digit on BLACK background —
  exactly matching MNIST format. No inversion needed.
"""

import numpy as np
from PIL import Image
import io
import base64


def preprocess(image_data: str) -> np.ndarray:
    """
    Convert a base64-encoded PNG (from the canvas) into a (1, 28, 28, 1) float32 array.

    Pipeline:
      1. Decode base64 → raw bytes
      2. Open with Pillow → PIL Image (RGBA)
      3. Convert to grayscale (L mode)
      4. Resize to 28×28 using LANCZOS downsampling
      5. Normalize pixel values to [0.0, 1.0]
      6. Add batch and channel dimensions → shape (1, 28, 28, 1)

    Args:
        image_data: Data URL string from canvas.toDataURL('image/png')
                    Format: "data:image/png;base64,<base64-string>"

    Returns:
        numpy array of shape (1, 28, 28, 1) and dtype float32.
        White stroke pixels will be near 1.0, black background near 0.0.
        This matches the MNIST training format exactly.
    """
    # Strip the data URL header to get raw base64
    if "," in image_data:
        image_data = image_data.split(",")[1]

    # Decode base64 → bytes → PIL Image
    img_bytes = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(img_bytes))

    # Convert RGBA → grayscale
    # Black background: (0, 0, 0, 255) → L=0
    # White stroke:     (255, 255, 255, 255) → L=255
    # Result: white digit on black background — matches MNIST ✓
    img = img.convert("L")

    # Resize to 28×28
    # LANCZOS is the highest-quality downsampling filter in Pillow —
    # it preserves stroke shape better than bilinear or nearest-neighbor.
    img = img.resize((28, 28), Image.LANCZOS)

    # Convert to numpy float32 array
    arr = np.array(img, dtype="float32")

    # Normalize: [0, 255] → [0.0, 1.0]
    # Same normalization applied to MNIST during training.
    arr = arr / 255.0

    # Add batch and channel dimensions: (28, 28) → (1, 28, 28, 1)
    # Conv2D expects: (batch_size, height, width, channels)
    arr = arr.reshape(1, 28, 28, 1)

    return arr
