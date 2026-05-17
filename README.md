# DigitVision

A full-stack AI web application that recognizes handwritten digits (0–9) in real time using a Convolutional Neural Network trained on MNIST.

Built step-by-step as a learning project — every design decision is documented in the source code comments.

## Architecture

```
frontend/   →  HTML5 Canvas drawing interface (Vanilla JS)
backend/    →  Flask REST API (Python)
model/      →  CNN definition, interactive training, evaluation
```

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r backend/requirements.txt

# 3. Train the model interactively
cd model
python train.py

# 4. Start the backend API
cd ../backend
python app.py

# 5. Open frontend/index.html in your browser
```

## Tech Stack

| Layer    | Technology              |
|----------|-------------------------|
| Frontend | HTML5 Canvas, Vanilla JS |
| Backend  | Python 3, Flask         |
| AI Model | TensorFlow / Keras      |
| Dataset  | MNIST (70,000 images)   |

## Project Structure

```
DigitVision/
├── frontend/
│   ├── index.html          # Main page
│   ├── css/style.css       # Styles
│   └── js/
│       ├── app.js          # Entry point
│       ├── canvas.js       # Drawing logic
│       ├── predict.js      # API communication
│       └── ui.js           # UI updates
├── backend/
│   ├── app.py              # Flask server + routes
│   ├── predict.py          # Prediction logic
│   ├── preprocess.py       # Image normalization
│   ├── model_loader.py     # Load saved model
│   └── requirements.txt    # Python dependencies
├── model/
│   ├── cnn.py              # CNN architecture
│   ├── train.py            # Interactive training script
│   ├── evaluate.py         # Test set evaluation + confusion matrix
│   ├── visualize.py        # Training curve plots
│   └── checkpoints/        # Saved model weights
└── docs/                   # Notes and experiment logs
```
