/**
 * app.js  —  Entry point. Wires up buttons and keyboard shortcuts.
 *
 * This file is intentionally tiny.
 * Its only job is: "when X happens, call Y".
 * All real logic lives in canvas.js, ui.js, and predict.js.
 *
 * This pattern is called an "event-driven" architecture — common
 * in both frontend and backend systems.
 */

document.addEventListener('DOMContentLoaded', () => {
  const predictBtn = document.getElementById('predictBtn');
  const clearBtn   = document.getElementById('clearBtn');

  // Predict button → run prediction pipeline
  predictBtn.addEventListener('click', () => {
    DigitPredict.run();
  });

  // Clear button → clear canvas and reset UI
  clearBtn.addEventListener('click', () => {
    DigitCanvas.clear();
    DigitUI.reset();
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter')  DigitPredict.run();   // Enter → predict
    if (e.key === 'Escape') {                      // Esc → clear
      DigitCanvas.clear();
      DigitUI.reset();
    }
  });
});
