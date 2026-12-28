"use strict";

const $ = id => document.getElementById(id);
const form = $("predict-form");
const button = $("predict-button");
const currency = n => Number(n).toLocaleString("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 0
});
const examples = {
  coastal: {MedInc:65000, HouseAge:28, AveRooms:5.6, AveBedrms:1.05,
    Population:1450, AveOccup:2.7, Latitude:34.05, Longitude:-118.45},
  inland: {MedInc:32000, HouseAge:21, AveRooms:5.2, AveBedrms:1.15,
    Population:1100, AveOccup:3.2, Latitude:36.75, Longitude:-119.77}
};
let report = null;
let modelReady = false;
let predictionSequence = 0;

function clearResult() {
  predictionSequence++;
  $("price").textContent = "—";
  $("form-error").hidden = true;
  $("out-of-range").hidden = true;
  button.disabled = !modelReady;
  button.innerHTML = 'Estimate housing value <span aria-hidden="true">→</span>';
}
form.addEventListener("input", clearResult);
$("reset").addEventListener("click", () => {form.reset(); clearResult();});
document.querySelectorAll("[data-example]").forEach(chip => {
  chip.addEventListener("click", () => {
    for (const [name, value] of Object.entries(examples[chip.dataset.example])) {
      form.elements[name].value = value;
    }
    clearResult();
  });
});
document.querySelectorAll(".nav-link").forEach(link => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach(el => el.classList.remove("active"));
    link.classList.add("active");
  });
});

function setStatus(ready, message) {
  modelReady = ready;
  button.disabled = !ready;
  $("notice").textContent = message;
  $("notice").classList.toggle("ready", ready);
  $("sidebar-dot").classList.toggle("ready", ready);
  $("sidebar-status").textContent = ready ? "Model ready" : "Training required";
}

function chartContext(id) {
  const canvas = $(id);
  const box = canvas.getBoundingClientRect();
  const width = Math.max(box.width, 1), height = Math.max(box.height, 1);
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {ctx, width, height};
}
const formatK = value => "$" + Math.round(value / 1000) + "k";

function axes(id, max, xLabel, xMax, xFormat) {
  const {ctx, width, height} = chartContext(id);
  const left = 53, right = width - 15, top = 17, bottom = height - 40;
  const x = value => left + (right - left) * value / xMax;
  const y = value => bottom - (bottom - top) * value / max;
  ctx.font = "10px Segoe UI, sans-serif";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const val = max * i / 4, cy = y(val);
    ctx.strokeStyle = "#e2e9f2";
    ctx.beginPath(); ctx.moveTo(left, cy); ctx.lineTo(right, cy); ctx.stroke();
    ctx.fillStyle = "#718096"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(formatK(val), left - 6, cy);
  }
  for (let i = 0; i <= 4; i++) {
    const val = xMax * i / 4;
    ctx.fillStyle = "#718096"; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(xFormat(val), x(val), bottom + 8);
  }
  ctx.fillStyle = "#60748a"; ctx.textAlign = "center";
  ctx.fillText(xLabel, (left + right) / 2, height - 13);
  return {ctx, x, y};
}
function emptyChart(id) {
  const {ctx, width, height} = chartContext(id);
  ctx.fillStyle = "#8293a8"; ctx.font = "12px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("No evaluation results yet", width / 2, height / 2);
}
function drawCharts() {
  if (!report || !report.ready) {
    emptyChart("loss-chart"); emptyChart("scatter-chart"); return;
  }
  const history = report.history;
  const lossMax = Math.max(10000, Math.ceil(Math.max(...history.flatMap(row =>
    [row.train_rmse, row.val_rmse])) / 10000) * 10000);
  const epochs = history.length;
  const loss = axes("loss-chart", lossMax, "Epoch", Math.max(4, epochs), n => String(Math.round(n)));
  for (const [key, color] of [["train_rmse", "#2466df"], ["val_rmse", "#07958f"]]) {
    loss.ctx.strokeStyle = color; loss.ctx.lineWidth = 2.3;
    loss.ctx.beginPath();
    history.forEach((row, i) => {
      const px = loss.x(row.epoch), py = loss.y(row[key]);
      if (i === 0) loss.ctx.moveTo(px, py); else loss.ctx.lineTo(px, py);
    });
    loss.ctx.stroke();
    loss.ctx.fillStyle = color;
    for (const row of history) {
      loss.ctx.beginPath(); loss.ctx.arc(loss.x(row.epoch), loss.y(row[key]), 2.7, 0, Math.PI*2); loss.ctx.fill();
    }
  }
  const max = Math.max(100000,
    Math.ceil(Math.max(...report.scatter.flat()) / 100000) * 100000);
  const scatter = axes("scatter-chart", max, "Actual value", max, formatK);
  scatter.ctx.fillStyle = "#2466df88";
  for (const [actual, predicted] of report.scatter) {
    scatter.ctx.beginPath();
    scatter.ctx.arc(scatter.x(actual), scatter.y(predicted), 2.5, 0, Math.PI * 2);
    scatter.ctx.fill();
  }
  scatter.ctx.strokeStyle = "#07958f";
  scatter.ctx.setLineDash([5, 4]);
  scatter.ctx.beginPath(); scatter.ctx.moveTo(scatter.x(0), scatter.y(0));
  scatter.ctx.lineTo(scatter.x(max), scatter.y(max)); scatter.ctx.stroke();
  scatter.ctx.setLineDash([]);
}

function displayMetrics(data) {
  $("metric-r2").textContent = data.scores.r2.toFixed(3);
  $("metric-mae").textContent = currency(data.scores.mae);
  $("metric-rmse").textContent = currency(data.scores.rmse);
  $("result-mae").textContent = currency(data.scores.mae);
  $("selected-model").textContent = data.selected_model;
  $("test-samples").textContent = data.test_samples.toLocaleString("en-US") + " test samples";
  const comparison = $("comparison");
  comparison.replaceChildren();
  const maximum = Math.max(1, ...data.comparison.map(row => row.val_rmse));
  for (const item of data.comparison) {
    const row = document.createElement("div");
    row.className = "compare-row";
    const title = document.createElement("span");
    title.textContent = item.name + (item.name === data.selected_model ? " ✓" : "");
    const track = document.createElement("div"); track.className = "compare-track";
    const bar = document.createElement("div");
    bar.className = "compare-bar" + (item.name === data.selected_model ? " best" : "");
    bar.style.width = Math.max(0, Math.min(100, item.val_rmse / maximum * 100)) + "%";
    track.appendChild(bar);
    const value = document.createElement("strong"); value.textContent = currency(item.val_rmse);
    row.append(title, track, value); comparison.appendChild(row);
  }
}

async function loadMetrics() {
  try {
    const response = await fetch("/api/metrics");
    report = await response.json();
    if (!response.ok || !report.ready) {
      setStatus(false, report.message || "Evaluation results unavailable.");
    } else {
      displayMetrics(report);
      setStatus(true, "Model ready. Enter your housing characteristics or try an example.");
    }
  } catch {
    setStatus(false, "Unable to connect to the Flask server. Start app.py and reload this page.");
  }
  drawCharts();
}
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!modelReady) return;
  clearResult();
  const sequence = predictionSequence;
  const payload = Object.fromEntries([...new FormData(form)].map(([key,value]) => [key, Number(value)]));
  // UI uses dollars; the dataset expects income in units of $10,000.
  payload.MedInc /= 10000;
  if (payload.AveBedrms > payload.AveRooms) {
    $("form-error").textContent = "Average bedrooms cannot exceed average rooms.";
    $("form-error").hidden = false; return;
  }
  button.disabled = true; button.textContent = "Estimating…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (sequence !== predictionSequence) return;
    if (!response.ok) throw new Error(result.error || "Prediction failed.");
    $("price").textContent = currency(result.price);
    if (result.outside_training_range.length) {
      $("out-of-range").textContent = "Caution: outside observed training ranges: " +
        result.outside_training_range.join(", ") + ". Estimate may be unreliable.";
      $("out-of-range").hidden = false;
    }
  } catch (error) {
    if (sequence !== predictionSequence) return;
    $("form-error").textContent = error.message;
    $("form-error").hidden = false;
  } finally {
    if (sequence === predictionSequence) {
      button.disabled = !modelReady;
      button.innerHTML = 'Estimate housing value <span aria-hidden="true">→</span>';
    }
  }
});
button.disabled = true;
window.addEventListener("resize", drawCharts);
loadMetrics();
