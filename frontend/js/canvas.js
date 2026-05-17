/**
 * canvas.js  —  Handles all drawing on the HTML5 Canvas element.
 *
 * WHY A SEPARATE FILE?
 *   Canvas drawing logic has nothing to do with AI predictions.
 *   Separating it means predict.js never touches mouse events,
 *   and canvas.js never knows about fetch() or APIs.
 *
 * WHAT IS HTML5 CANVAS?
 *   A <canvas> element is a pixel-based drawing surface.
 *   JavaScript draws on it imperatively: "draw a circle here",
 *   "draw a line from A to B".  Unlike DOM elements, there are
 *   no objects on the canvas — just pixels.
 *
 * IMPORTANT — BLACK BACKGROUND:
 *   We explicitly fill the canvas with black on init and clear.
 *   WHY: canvas.toDataURL() only exports painted pixels, not CSS styles.
 *   Without this fill, the "background" exports as transparent (alpha=0),
 *   which PIL reads as black luminance — correct by accident but fragile.
 *   An explicit black fill makes the export deterministic and matches
 *   the MNIST format (white digit on black background) reliably.
 *
 * PUBLIC API (used by app.js and predict.js):
 *   DigitCanvas.getImageData()  → base64 PNG data URL
 *   DigitCanvas.clear()
 *   DigitCanvas.isEmpty()       → boolean
 */

const DigitCanvas = (() => {
  // ── State ────────────────────────────────────────────────────
  let isDrawing  = false;
  let lastX      = 0;
  let lastY      = 0;
  let hasContent = false;

  // ── DOM references ───────────────────────────────────────────
  const canvas  = document.getElementById('drawingCanvas');
  const ctx     = canvas.getContext('2d');
  const hint    = document.getElementById('canvasHint');
  const wrapper = canvas.closest('.canvas-wrapper');

  // ── Canvas context defaults ──────────────────────────────────
  ctx.strokeStyle = '#ffffff';   // white stroke — matches MNIST digit color
  ctx.lineWidth   = 22;
  ctx.lineCap     = 'round';     // smooth end caps on each stroke
  ctx.lineJoin    = 'round';     // smooth joins between segments

  // ── Fill with solid black ────────────────────────────────────
  // This ensures toDataURL() exports real black pixels (not transparent).
  // MNIST was trained on white digits on a BLACK background — we must match that.
  function fillBlack() {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  // Paint black immediately on page load
  fillBlack();

  // ── Drawing helpers ──────────────────────────────────────────
  function getPos(e) {
    // Normalise mouse + touch events to canvas-local coordinates.
    const rect   = canvas.getBoundingClientRect();
    const scaleX = canvas.width  / rect.width;
    const scaleY = canvas.height / rect.height;
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top)  * scaleY,
    };
  }

  function startDraw(e) {
    e.preventDefault();
    isDrawing = true;
    const { x, y } = getPos(e);
    lastX = x; lastY = y;

    // Draw a dot for click-without-drag
    ctx.beginPath();
    ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    hasContent = true;
    hint.classList.add('hidden');
    wrapper.classList.add('active');
  }

  function draw(e) {
    if (!isDrawing) return;
    e.preventDefault();

    const { x, y } = getPos(e);

    // Draw a smooth line from the last position to the current one.
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();

    lastX = x; lastY = y;
  }

  function stopDraw() {
    isDrawing = false;
    wrapper.classList.remove('active');
  }

  // ── Event listeners ──────────────────────────────────────────
  // Mouse
  canvas.addEventListener('mousedown',  startDraw);
  canvas.addEventListener('mousemove',  draw);
  canvas.addEventListener('mouseup',    stopDraw);
  canvas.addEventListener('mouseleave', stopDraw);

  // Touch (mobile)
  canvas.addEventListener('touchstart', startDraw, { passive: false });
  canvas.addEventListener('touchmove',  draw,      { passive: false });
  canvas.addEventListener('touchend',   stopDraw);

  // ── Brush size control ───────────────────────────────────────
  const brushSlider = document.getElementById('brushSize');
  const brushLabel  = document.getElementById('brushSizeLabel');

  brushSlider.addEventListener('input', () => {
    ctx.lineWidth = parseInt(brushSlider.value, 10);
    brushLabel.textContent = brushSlider.value;
  });

  // ── Public API ───────────────────────────────────────────────
  return {
    /**
     * Export the canvas as a base64-encoded PNG data URL.
     * The solid black background ensures the exported image is
     * always white-digit-on-black, matching the MNIST training format.
     */
    getImageData() {
      return canvas.toDataURL('image/png');
    },

    /**
     * Clear the canvas back to solid black and reset state.
     */
    clear() {
      fillBlack();
      hasContent = false;
      hint.classList.remove('hidden');
    },

    /**
     * True if the user hasn't drawn anything yet.
     */
    isEmpty() {
      return !hasContent;
    },
  };
})();
