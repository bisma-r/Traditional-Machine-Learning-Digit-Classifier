// Drawing canvas + live prediction client.

const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const brushInput = document.getElementById("brush");
const autoPredict = document.getElementById("auto-predict");
const preview = document.getElementById("preview");
const topPred = document.getElementById("top-pred");
const consensus = document.getElementById("consensus");
const modelCards = document.querySelectorAll(".model-card");

ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "#000";

let drawing = false;
let lastX = 0, lastY = 0;
let dirty = false;
let scheduled = null;
let inflight = false;

function resetPad() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, pad.width, pad.height);
}
resetPad();

function getPos(e) {
  const rect = pad.getBoundingClientRect();
  const cx = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
  const cy = (e.touches ? e.touches[0].clientY : e.clientY) - rect.top;
  return [cx * pad.width / rect.width, cy * pad.height / rect.height];
}

function startDraw(e) {
  e.preventDefault();
  drawing = true;
  [lastX, lastY] = getPos(e);
  ctx.lineWidth = parseInt(brushInput.value, 10);
  ctx.beginPath();
  ctx.moveTo(lastX, lastY);
  ctx.lineTo(lastX + 0.01, lastY + 0.01);
  ctx.stroke();
}
function moveDraw(e) {
  if (!drawing) return;
  e.preventDefault();
  const [x, y] = getPos(e);
  ctx.lineWidth = parseInt(brushInput.value, 10);
  ctx.beginPath();
  ctx.moveTo(lastX, lastY);
  ctx.lineTo(x, y);
  ctx.stroke();
  lastX = x; lastY = y;
  dirty = true;
}
function endDraw(e) {
  if (!drawing) return;
  e && e.preventDefault();
  drawing = false;
  if (autoPredict.checked && dirty) schedulePredict();
}

pad.addEventListener("mousedown", startDraw);
pad.addEventListener("mousemove", moveDraw);
window.addEventListener("mouseup", endDraw);
pad.addEventListener("touchstart", startDraw, { passive: false });
pad.addEventListener("touchmove",  moveDraw,  { passive: false });
window.addEventListener("touchend", endDraw);

clearBtn.addEventListener("click", () => {
  resetPad();
  preview.src = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='112' height='112'/>";
  topPred.textContent = "—";
  consensus.textContent = "";
  modelCards.forEach(c => {
    c.classList.remove("flash");
    c.querySelector("[data-pred]").textContent = "—";
    c.querySelector("[data-time]").textContent = "—";
    c.querySelectorAll(".bar-fill").forEach(b => { b.style.width = "0%"; b.classList.remove("top"); });
    c.querySelectorAll(".bar-val").forEach(v => v.textContent = "—");
  });
  dirty = false;
});

predictBtn.addEventListener("click", () => predict());

function schedulePredict() {
  clearTimeout(scheduled);
  scheduled = setTimeout(() => { if (!inflight) predict(); }, 220);
}

// Build a copy of the drawing where strokes are opaque on transparent bg —
// makes server-side cropping/centering trivial.
function buildSendImage() {
  const off = document.createElement("canvas");
  off.width = pad.width; off.height = pad.height;
  const octx = off.getContext("2d");
  const img = ctx.getImageData(0, 0, pad.width, pad.height);
  const out = octx.createImageData(pad.width, pad.height);
  for (let i = 0; i < img.data.length; i += 4) {
    // Pad is white (255) with black strokes (0). Ink amount = 255 - gray.
    const r = img.data[i], g = img.data[i+1], b = img.data[i+2];
    const gray = (r + g + b) / 3;
    const ink = 255 - gray;
    out.data[i] = out.data[i+1] = out.data[i+2] = 255;
    out.data[i+3] = ink;
  }
  octx.putImageData(out, 0, 0);
  return off.toDataURL("image/png");
}

async function predict() {
  if (inflight) return;
  inflight = true;
  predictBtn.disabled = true;
  try {
    const payload = { image: buildSendImage() };
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error("server " + resp.status);
    const data = await resp.json();
    render(data);
  } catch (err) {
    console.error(err);
    topPred.textContent = "!";
    consensus.textContent = "prediction failed: " + err.message;
  } finally {
    inflight = false;
    predictBtn.disabled = false;
    dirty = false;
  }
}

function render(data) {
  preview.src = data.preview;

  const votes = {};
  data.results.forEach(r => {
    votes[r.prediction] = (votes[r.prediction] || 0) + 1;
  });
  const top = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
  topPred.textContent = top[0];
  consensus.textContent = `${top[1]} of ${data.results.length} models agree`;

  data.results.forEach(r => {
    const card = document.querySelector(`.model-card[data-model="${r.model}"]`);
    if (!card) return;
    card.classList.remove("flash");
    void card.offsetWidth;
    card.classList.add("flash");

    card.querySelector("[data-pred]").textContent = r.prediction;
    card.querySelector("[data-time]").textContent = r.ms + " ms";

    const probs = r.probabilities;
    const fills = card.querySelectorAll(".bar-fill");
    const vals  = card.querySelectorAll(".bar-val");
    if (probs) {
      const maxIdx = probs.indexOf(Math.max(...probs));
      probs.forEach((p, i) => {
        fills[i].style.width = (p * 100).toFixed(1) + "%";
        fills[i].classList.toggle("top", i === maxIdx);
        vals[i].textContent = (p * 100).toFixed(1) + "%";
      });
    } else {
      probs_zero(fills, vals);
      // Model returned no probabilities — highlight the predicted bar.
      fills[r.prediction].style.width = "100%";
      fills[r.prediction].classList.add("top");
      vals[r.prediction].textContent = "100%";
    }
  });
}

function probs_zero(fills, vals) {
  fills.forEach(f => { f.style.width = "0%"; f.classList.remove("top"); });
  vals.forEach(v => v.textContent = "0%");
}
