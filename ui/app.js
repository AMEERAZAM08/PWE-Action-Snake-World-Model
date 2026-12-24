const $ = (id) => document.getElementById(id);
let autoplayTimer = null;
let autoplayRunning = false;
let autoplayBusy = false;

async function api(path, body) {
  const opts = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || res.statusText);
  return data;
}

function png(b64) {
  return `data:image/png;base64,${b64}`;
}

function setStatus(text) {
  $("status").textContent = text;
}

function renderHistory(history) {
  $("history").innerHTML = (history || []).map((row) => `
    <tr>
      <td>${row.t}</td>
      <td>${row.action_name}</td>
      <td>${row.p_food.toFixed(2)}</td>
      <td>${row.real_food}</td>
      <td>${row.p_collision.toFixed(2)}</td>
      <td>${row.real_collision}</td>
      <td>${row.real_score}</td>
      <td>${row.pred_score.toFixed(2)}</td>
      <td>${row.head_err.toFixed(1)}</td>
    </tr>
  `).join("");
}

function renderState(state) {
  if (state.model) $("model").value = state.model;
  $("real").src = png(state.real_png);
  $("realScore").textContent = state.real_score;
  $("predScore").textContent = Number(state.pred_score || 0).toFixed(2);
  if (state.imagined_png) $("imagined").src = png(state.imagined_png);
  if (state.event) {
    $("action").textContent = state.event.action_name;
    $("pFood").textContent = state.event.p_food.toFixed(2);
    $("pCol").textContent = state.event.p_collision.toFixed(2);
    $("headErr").textContent = state.event.head_err.toFixed(1);
    $("cellAcc").textContent = state.event.cell_acc.toFixed(3);
  }
  renderHistory(state.history);
  setStatus(`${state.model} · seed ${state.seed}${state.done ? " · episode finished" : ""}`);
}

async function refreshStatus() {
  const status = await api("/api/status");
  $("model").value = status.model;
  setStatus(`${status.config} · ${status.device} · ${status.model}`);
}

async function reset() {
  stopAutoplay();
  $("openloop").hidden = true;
  const state = await api("/api/reset", { seed: Number($("seed").value) });
  $("imagined").removeAttribute("src");
  renderState(state);
}

async function step(action) {
  const policy = action === undefined ? $("policy").value : "manual";
  const state = await api("/api/step", { policy, action });
  renderState(state);
  return state;
}

async function imagine() {
  stopAutoplay();
  const result = await api("/api/imagine", { horizon: 8, policy: $("policy").value === "manual" ? "random" : $("policy").value });
  $("openloop").hidden = false;
  $("imaginedStrip").innerHTML = result.steps.map((s) => `<img alt="imagined ${s.k}" src="${png(s.imagined_png)}" />`).join("");
  $("realStrip").innerHTML = result.steps.map((s) => s.real_png ? `<img alt="real ${s.k}" src="${png(s.real_png)}" />` : "").join("");
}

function stopAutoplay() {
  autoplayRunning = false;
  if (autoplayTimer) {
    clearTimeout(autoplayTimer);
    autoplayTimer = null;
  }
  $("autoplay").textContent = "Autoplay";
}

async function autoplayTick() {
  if (!autoplayRunning || autoplayBusy) return;
  autoplayBusy = true;
  try {
    const state = await step();
    if (state.done) {
      stopAutoplay();
      setStatus(`${state.model} · seed ${state.seed} · episode finished`);
      return;
    }
  } catch (err) {
    stopAutoplay();
    setStatus(err.message);
    return;
  } finally {
    autoplayBusy = false;
  }
  if (autoplayRunning) autoplayTimer = setTimeout(autoplayTick, 180);
}

async function toggleAutoplay() {
  if (autoplayRunning) {
    stopAutoplay();
    return;
  }
  if ($("policy").value === "manual") $("policy").value = "mpc";
  const current = await api("/api/state");
  if (current.done) await reset();
  autoplayRunning = true;
  $("autoplay").textContent = "Stop";
  setStatus(`autoplay · ${$("policy").value}`);
  await autoplayTick();
}

window.addEventListener("DOMContentLoaded", async () => {
  try {
    await refreshStatus();
    const state = await api("/api/state");
    renderState(state);
  } catch (err) {
    setStatus(err.message);
  }

  $("reset").onclick = () => reset().catch((err) => setStatus(err.message));
  $("imagine").onclick = () => imagine().catch((err) => setStatus(err.message));
  $("autoplay").onclick = () => toggleAutoplay();
  $("model").onchange = async () => {
    try {
      stopAutoplay();
      const state = await api("/api/model", { model: $("model").value, seed: Number($("seed").value) });
      $("imagined").removeAttribute("src");
      renderState(state);
    } catch (err) {
      setStatus(err.message);
    }
  };
  document.querySelectorAll("[data-action]").forEach((btn) => {
    btn.onclick = () => step(Number(btn.dataset.action)).catch((err) => setStatus(err.message));
  });
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft" || ev.key === "a") step(0).catch((err) => setStatus(err.message));
    if (ev.key === "ArrowUp" || ev.key === "w" || ev.key === " ") step(1).catch((err) => setStatus(err.message));
    if (ev.key === "ArrowRight" || ev.key === "d") step(2).catch((err) => setStatus(err.message));
  });
});
