/**
 * predict.js  —  Send the canvas image to the backend API and return results.
 *
 * WHY SEPARATE?
 *   This is the only file that knows about the network.
 *   If you change the API URL, add auth headers, or swap to WebSockets,
 *   you change it here and nowhere else.
 *
 * HOW FRONTEND ↔ BACKEND COMMUNICATION WORKS:
 *   1. JavaScript calls fetch() with the API URL and a JSON body.
 *   2. fetch() sends an HTTP POST request to the Flask server.
 *   3. Flask processes it, runs the model, and returns JSON.
 *   4. JavaScript reads the JSON and passes it to DigitUI.showResult().
 *
 *   This is the exact same pattern used by every modern web app —
 *   Twitter, Gmail, Spotify all work this way.
 *
 * PUBLIC API:
 *   DigitPredict.run()  — async, reads from DigitCanvas, updates DigitUI
 */

const DigitPredict = (() => {
  const API_URL = 'http://localhost:5000/api/predict';

  return {
    async run() {
      // Guard: don't predict on an empty canvas
      if (DigitCanvas.isEmpty()) {
        DigitUI.setStatus('Please draw a digit first.', 'error');
        return;
      }

      DigitUI.showLoading();

      // Get the canvas as a base64 PNG data URL
      const imageData = DigitCanvas.getImageData();

      try {
        /**
         * fetch() is the modern browser API for making HTTP requests.
         *
         * method: 'POST' — we're sending data, not just reading a page.
         * headers: tell the server the body is JSON.
         * body: JSON.stringify() converts the JS object to a JSON string.
         *
         * The 'await' pauses execution here until the server responds.
         * Without await, code would continue before the response arrives.
         */
        const response = await fetch(API_URL, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: imageData }),
        });

        if (!response.ok) {
          // HTTP error (4xx / 5xx)
          const err = await response.json().catch(() => ({}));
          throw new Error(err.error || `Server error ${response.status}`);
        }

        // Parse the JSON response body into a JavaScript object
        const data = await response.json();
        DigitUI.showResult(data);

      } catch (error) {
        if (error.name === 'TypeError' && error.message.includes('fetch')) {
          DigitUI.showError('Cannot reach the server. Is backend/app.py running?');
        } else {
          DigitUI.showError(error.message);
        }
      }
    },
  };
})();
