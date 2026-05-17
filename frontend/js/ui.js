/**
 * ui.js  —  Update the result panel with prediction output.
 *
 * WHY SEPARATE?
 *   UI updates are pure DOM manipulation — no math, no network.
 *   predict.js calls these functions with data and doesn't care
 *   how the DOM is structured.  You can redesign the HTML/CSS
 *   without touching any prediction or API logic.
 *
 * PUBLIC API:
 *   DigitUI.showLoading()
 *   DigitUI.showResult(data)   — data: { predicted_digit, confidence, probabilities }
 *   DigitUI.showError(message)
 *   DigitUI.reset()
 *   DigitUI.setStatus(message, type)  — type: 'loading' | 'success' | 'error' | ''
 */

const DigitUI = (() => {
  const digitPlaceholder  = document.getElementById('digitPlaceholder');
  const confidenceWrapper = document.getElementById('confidenceWrapper');
  const predictedDigit    = document.getElementById('predictedDigit');
  const confidenceFill    = document.getElementById('confidenceFill');
  const confidenceLabel   = document.getElementById('confidenceLabel');
  const probChart         = document.getElementById('probChart');
  const statusBar         = document.getElementById('statusBar');

  // Build the 10-bar probability chart on first call
  function buildProbChart() {
    if (probChart.children.length > 0) return;  // already built
    for (let d = 0; d <= 9; d++) {
      probChart.innerHTML += `
        <div class="prob-row" id="probRow${d}">
          <span class="prob-label">${d}</span>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" id="probFill${d}" style="width:0%"></div>
          </div>
          <span class="prob-value" id="probVal${d}">0%</span>
        </div>`;
    }
  }

  function updateProbChart(probabilities, topDigit) {
    buildProbChart();
    probabilities.forEach((p, d) => {
      const fill = document.getElementById(`probFill${d}`);
      const val  = document.getElementById(`probVal${d}`);
      const pct  = (p * 100).toFixed(1) + '%';
      fill.style.width = pct;
      val.textContent  = pct;
      const isTop = d === topDigit;
      fill.classList.toggle('top', isTop);
      val.classList.toggle('top', isTop);
    });
  }

  return {
    showLoading() {
      digitPlaceholder.textContent = '…';
      digitPlaceholder.style.color = '';
      digitPlaceholder.style.display = 'block';
      confidenceWrapper.style.display = 'none';
      this.setStatus('Asking the AI…', 'loading');
    },

    showResult({ predicted_digit, confidence, probabilities }) {
      // Swap placeholder for the real result
      digitPlaceholder.style.display = 'none';
      confidenceWrapper.style.display = 'flex';

      predictedDigit.textContent = predicted_digit;

      const pct = Math.round(confidence * 100);
      confidenceFill.style.width = pct + '%';
      confidenceLabel.textContent = `${pct}% confidence`;

      updateProbChart(probabilities, predicted_digit);
      this.setStatus(`Predicted: ${predicted_digit} with ${pct}% confidence`, 'success');
    },

    showError(message) {
      digitPlaceholder.textContent = '!';
      digitPlaceholder.style.color = '#f87171';
      digitPlaceholder.style.display = 'block';
      confidenceWrapper.style.display = 'none';
      this.setStatus(message, 'error');
    },

    reset() {
      digitPlaceholder.textContent = '?';
      digitPlaceholder.style.color = '';
      digitPlaceholder.style.display = 'block';
      confidenceWrapper.style.display = 'none';
      buildProbChart();
      for (let d = 0; d <= 9; d++) {
        document.getElementById(`probFill${d}`).style.width = '0%';
        document.getElementById(`probVal${d}`).textContent  = '0%';
        document.getElementById(`probFill${d}`).classList.remove('top');
        document.getElementById(`probVal${d}`).classList.remove('top');
      }
      this.setStatus('Draw a digit and press Predict', '');
    },

    setStatus(message, type = '') {
      statusBar.textContent = message;
      statusBar.className   = 'status-bar';
      if (type) statusBar.classList.add(type);
    },
  };
})();
