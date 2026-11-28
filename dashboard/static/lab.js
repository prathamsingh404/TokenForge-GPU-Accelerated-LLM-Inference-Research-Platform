'use strict';
const el = id => document.getElementById(id);
const state = {model: null, precision: null, loading: false, generating: false, points: [], suite: null};

function status(id, text, error = false) {
  el(id).textContent = text;
  el(id).dataset.error = String(error);
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = data.detail;
    throw new Error(Array.isArray(detail) ? detail.map(item => item.msg).join('. ') :
      detail || ('Request failed (HTTP ' + response.status + ')'));
  }
  return response;
}
const post = (url, data) => request(url, {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
});

async function stream(response, callback) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, {stream: true});
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (frame.startsWith('data: ')) callback(JSON.parse(frame.slice(6)));
      }
    }
  } finally { reader.releaseLock(); }
}

function buttons() {
  const chosen = el('model').value.trim();
  const ready = state.model && chosen === state.model && state.precision === el('precision').value.toLowerCase();
  const busy = state.loading || state.generating;
  for (const id of ['model', 'precision', 'kv']) el(id).disabled = busy;
  el('load').disabled = busy || !chosen || Boolean(ready);
  el('generate').disabled = busy || !ready || !el('prompt').value.trim();
  el('load').classList.toggle('primary', !ready);
  el('generate').classList.toggle('primary', Boolean(ready));
  el('load').textContent = state.loading ? 'Loading model…' : ready ? 'Model loaded' : 'Load model';
  el('generate').textContent = state.generating ? 'Generating…' : 'Generate text';
}

async function refresh(initial = false) {
  try {
    const {env, gpu} = await (await request('/api/stats')).json();
    el('connection').textContent = 'Server connected';
    el('connection').dataset.online = 'true';
    el('device').textContent = gpu?.name || 'GPU unavailable';
    el('runtime').textContent = 'PyTorch ' + env.pytorch_version + (env.cuda_version ? ' · CUDA ' + env.cuda_version : '');
    el('memory').textContent = gpu ? (gpu.vram_used_mb / 1024).toFixed(2) : '—';
    el('capacity').textContent = gpu ? 'of ' + (gpu.vram_total_mb / 1024).toFixed(2) + ' GiB device-wide' : 'Telemetry unavailable';
    if (!state.loading) {
      state.model = env.model;
      state.precision = env.quantization;
      if (initial && state.model) {
        el('model').value = state.model;
        el('precision').value = state.precision.toUpperCase();
        status('model-status', 'Active checkpoint: ' + state.model);
      }
      if (document.activeElement !== el('kv')) el('kv').checked = env.kv_cache;
    }
  } catch {
    el('connection').textContent = 'Server unavailable';
    el('connection').dataset.online = 'false';
    state.model = null;
    el('memory').textContent = '—';
    el('capacity').textContent = 'Telemetry unavailable';
  }
  buttons();
}

function plot() {
  const canvas = el('trace'), ctx = canvas.getContext('2d');
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale);
  ctx.scale(scale, scale);
  ctx.strokeStyle = '#54665a'; ctx.lineWidth = 1;
  for (let y = 4; y <= h - 3; y += (h - 8) / 2) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  if (!state.points.length) return;
  const peak = Math.max(1, ...state.points);
  ctx.strokeStyle = '#ff9a69'; ctx.lineWidth = 2;
  ctx.beginPath();
  state.points.forEach((v, i) => {
    const x = 2 + i / Math.max(1, state.points.length - 1) * (w - 4);
    const y = h - 4 - (h - 8) * v / peak;
    if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
  });
  ctx.stroke();
  el('trace-note').textContent = state.points.length + ' tokens · peak ' + peak.toFixed(1) + ' tok/s';
}
new ResizeObserver(plot).observe(el('trace'));
['model','prompt','precision'].forEach(id => el(id).addEventListener('input', buttons));
el('model-form').onsubmit = async event => {
  event.preventDefault(); state.loading = true; buttons();
  status('model-status', 'Loading checkpoint and tokenizer…');
  try {
    const model = el('model').value.trim(), precision = el('precision').value.toLowerCase();
    await post('/api/model/load', {model_id: model, quantization: precision});
    state.model = model; state.precision = precision;
    status('model-status', 'Active checkpoint: ' + model);
    status('generation-status', 'Ready for a prompt.');
  } catch (error) { state.model = null; status('model-status', error.message, true); }
  finally { state.loading = false; buttons(); }
};
el('kv').onchange = async () => {
  const enabled = el('kv').checked;
  try { await post('/api/optimization/toggle', {optimization:'kv_cache', enabled}); }
  catch(error) { el('kv').checked = !enabled; status('model-status', error.message, true); }
};
el('generate-form').onsubmit = async event => {
  event.preventDefault();
  if (el('generate').disabled) return;
  const prompt = el('prompt').value.trim();
  state.generating = true; state.points = []; buttons(); plot();
  el('rate').textContent = el('ttft').textContent = '—';
  el('trace-note').textContent = 'Waiting for first token';
  el('capture').textContent = 'Recording';
  status('generation-status','Generating text…');
  const turn = document.createElement('article'), title = document.createElement('b'), output = document.createElement('p');
  turn.className = 'turn'; title.textContent = prompt; turn.append(title,output); el('history').prepend(turn);
  try {
    await stream(await post('/api/generate', {prompt, max_new_tokens: Number(el('limit').value)}), data => {
      if (data.error) throw new Error(data.error);
      output.textContent = data.text;
      if (data.step === 1) el('ttft').textContent = data.elapsed_ms.toFixed(1);
      el('rate').textContent = data.active_throughput.toFixed(1);
      state.points.push(data.active_throughput); plot();
    });
    if (!state.points.length) throw new Error('Generation ended before a token arrived.');
    status('generation-status','Generation complete. ' + state.points.length + ' tokens received.');
    el('capture').textContent = 'Last generation';
  } catch(error) { status('generation-status',error.message,true); el('capture').textContent = 'Generation interrupted'; }
  finally { state.generating = false; buttons(); }
};
async function runs() {
  try {
    const {data} = await (await request('/api/experiments/compare?phase=inference&metric=throughput_avg')).json();
    const body = el('runs').tBodies[0]; body.replaceChildren();
    for (const row of data.slice().reverse()) {
      const tr = body.insertRow();
      for (const value of [row.id,row.model_name,row.quantization,Number(row.metric_value).toFixed(2)]) tr.insertCell().textContent = value;
    }
    el('runs').hidden = data.length === 0;
    status('runs-status',data.length ? 'Mean throughput for each run saved to the local database.' : 'No inference benchmark has been saved to this database.');
  } catch(error) { status('runs-status',error.message,true); }
}
el('suite-form').onsubmit = async event => {
  event.preventDefault();
  const controller = new AbortController();
  state.suite = controller;
  el('run-suite').disabled = el('suite').disabled = true; el('stop-suite').hidden = false;
  el('log-panel').open = true; el('log').textContent = ''; status('suite-status','Suite running…');
  let exitCode;
  try {
    await stream(await request('/api/benchmark/run?suite=' + encodeURIComponent(el('suite').value), {signal:controller.signal}), data => {
      el('log').append(document.createTextNode(data.output + '\n'));
      el('log').scrollTop = el('log').scrollHeight;
      if ('exit_code' in data) exitCode = data.exit_code;
    });
    if (exitCode !== 0) throw new Error('Suite failed or disconnected. Inspect the experiment log.');
    status('suite-status','Suite complete.'); await runs();
  } catch(error) { status('suite-status',controller.signal.aborted ? 'Suite stopped.' : error.message,!controller.signal.aborted); }
  finally { state.suite = null; el('run-suite').disabled = el('suite').disabled = false; el('stop-suite').hidden = true; }
};
el('stop-suite').onclick = () => state.suite?.abort();
el('profile').onclick = async () => {
  if (!el('model').reportValidity()) return;
  el('profile').disabled = true; status('profile-status','Capturing CUDA operations…');
  try {
    await post('/api/profile/run?model_id=' + encodeURIComponent(el('model').value.trim()), {});
    el('report').hidden = false; status('profile-status','Trace report ready.');
  } catch(error) { status('profile-status',error.message,true); }
  finally { el('profile').disabled = false; }
};
function navState() {
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === (location.hash || '#workspace')) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('hashchange',navState);
navState(); refresh(true); runs(); setInterval(() => refresh(), 5000);
