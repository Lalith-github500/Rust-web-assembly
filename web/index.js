import init, { MnistModel } from './pkg/mnist_burn.js';

const canvas  = document.getElementById('draw');
const ctx     = canvas.getContext('2d');
const status  = document.getElementById('status');
let model     = null;
let isDrawing = false;

// ── Load WASM + weights ───────────────────────────────────────────
async function loadModel() {
  await init();
  status.textContent = 'Loading weights...';

  // Fetch the weights file as raw bytes
  const response = await fetch('./model_weights/model_final.bin');
  const weights  = new Uint8Array(await response.arrayBuffer());

  model = new MnistModel(Array.from(weights));
  status.textContent = 'Ready — draw a digit!';
  renderChart(new Array(10).fill(0));
}
loadModel().catch(e => {
  status.textContent = 'Failed to load: ' + e;
  console.error(e);
});

// ── Canvas drawing ────────────────────────────────────────────────
ctx.lineWidth   = 18;
ctx.lineCap     = 'round';
ctx.lineJoin    = 'round';
ctx.strokeStyle = '#000000';

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const src  = e.touches ? e.touches[0] : e;
  return { x: src.clientX - rect.left, y: src.clientY - rect.top };
}

canvas.addEventListener('mousedown', e => {
  isDrawing = true;
  ctx.beginPath();
  ctx.moveTo(getPos(e).x, getPos(e).y);
});
canvas.addEventListener('mousemove', e => {
  if (!isDrawing) return;
  const { x, y } = getPos(e);
  ctx.lineTo(x, y);
  ctx.stroke();
  runInference();
});
canvas.addEventListener('mouseup',    () => isDrawing = false);
canvas.addEventListener('mouseleave', () => isDrawing = false);

canvas.addEventListener('touchstart', e => {
  e.preventDefault();
  isDrawing = true;
  ctx.beginPath();
  ctx.moveTo(getPos(e).x, getPos(e).y);
}, { passive: false });
canvas.addEventListener('touchmove', e => {
  e.preventDefault();
  if (!isDrawing) return;
  const { x, y } = getPos(e);
  ctx.lineTo(x, y);
  ctx.stroke();
  runInference();
}, { passive: false });
canvas.addEventListener('touchend', () => isDrawing = false);

function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  renderChart(new Array(10).fill(0));
}
window.clearCanvas = clearCanvas;

// ── Inference ─────────────────────────────────────────────────────
function runInference() {
  if (!model) return;
  const small  = document.createElement('canvas');
  small.width  = 28;
  small.height = 28;
  const sctx   = small.getContext('2d');
  sctx.drawImage(canvas, 0, 0, 28, 28);

  const imgData = sctx.getImageData(0, 0, 28, 28).data;
  const pixels  = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    pixels[i] = imgData[i * 4 + 3] / 255.0;
  }

  const probs = model.infer(Array.from(pixels));
  renderChart(probs);
}

// ── Bar chart ─────────────────────────────────────────────────────
function renderChart(probs) {
  const chart = document.getElementById('chart');
  chart.innerHTML = '';
  for (let i = 0; i < 10; i++) {
    const pct = probs[i] * 100;
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <div class="bar-digit">${i}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct.toFixed(1)}%"></div>
      </div>
      <div class="bar-pct">${pct.toFixed(2)}%</div>`;
    chart.appendChild(row);
  }
}