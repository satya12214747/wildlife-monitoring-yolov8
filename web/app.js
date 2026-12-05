/*
 * AI Wildlife & Fire Surveillance: in-browser live demo.
 *
 * A port of final_demo.py to the browser. Both YOLOv8 models run locally with
 * ONNX Runtime Web (WebGPU when available, otherwise WebAssembly), so no frame
 * ever leaves the visitor's device.
 *
 *   models/wildlife.onnx  custom YOLOv8s, 10 animals + fire, output [1, 15, N]
 *   models/person.onnx    COCO YOLOv8n, only class 0 (person) used, output [1, 84, N]
 */
"use strict";

// ------------------------------------------------------------------ config
const INPUT_SIZE = 416; // must match the imgsz used in the ONNX export
const WILD_CLASSES = ["bear", "deer", "duck", "fox", "parrot", "rabbit",
  "raccoon", "red_panda", "squirrel", "tiger", "fire"];
const DANGEROUS_ANIMALS = new Set(["tiger", "bear"]);
const FIRE_CONFIRM_FRAMES = 5;    // fire must be seen this many frames in a row
const ALERT_COOLDOWN_MS = 5000;   // minimum gap between alarm sounds
const IOU_THRESHOLD = 0.45;
// Protected zone as fractions of the frame width/height (same as final_demo.py)
const PROTECTED_ZONE = [[0.15, 0.25], [0.85, 0.25], [0.85, 0.95], [0.15, 0.95]];

const COLORS = { red: "#e53935", orange: "#fb8c00", green: "#43a047", blue: "#1e88e5" };

// ------------------------------------------------------------------ dom
const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
const ui = {
  placeholder: $("placeholder"), loadText: $("loadText"), loadSub: $("loadSub"), progress: $("progressBar"),
  status: $("statusText"), backend: $("backendText"), fps: $("fpsText"), count: $("countText"),
  alerts: $("alertBox"),
  btnCamera: $("btnCamera"), btnSwitch: $("btnSwitch"), btnStop: $("btnStop"),
  btnSample: $("btnSample"), fileInput: $("fileInput"),
  sConf: $("sConf"), sFire: $("sFire"), sPerson: $("sPerson"),
  oConf: $("oConf"), oFire: $("oFire"), oPerson: $("oPerson"),
  cZone: $("cZone"), cSound: $("cSound"),
};

// ------------------------------------------------------------------ state
let wildSession = null, personSession = null, backend = "";
let stream = null, facingMode = "environment";
let running = false, loopToken = 0;
let fireStreak = 0, lastAlarm = 0;
const lastLogged = {};
const alarm = new Audio("alert.mp3");

const prepCanvas = document.createElement("canvas");
prepCanvas.width = prepCanvas.height = INPUT_SIZE;
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

// ------------------------------------------------------------------ model loading
/**
 * Download a file as an ArrayBuffer and report progress.
 *
 * Content-Length must NOT be used to size the buffer: GitHub Pages gzips .onnx
 * files on the fly, so Content-Length is the *compressed* size, while the body
 * stream yields *decompressed* bytes (about 15% more). Chunks are collected and
 * joined at the end instead. The real size comes from models/manifest.json when
 * available, and Content-Length is only used as a total for uncompressed responses.
 */
async function fetchWithProgress(url, onProgress, expected = null) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const encoding = (res.headers.get("content-encoding") || "identity").toLowerCase();
  const headerLength = Number(res.headers.get("content-length")) || 0;
  const total = expected?.bytes || (encoding === "identity" ? headerLength : 0);

  let buffer;
  if (!res.body) {
    buffer = await res.arrayBuffer();
  } else {
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (total) onProgress(Math.min(received / total, 0.99));
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) { out.set(c, offset); offset += c.length; }
    buffer = out.buffer;
  }

  if (expected) await verifyDownload(url, buffer, expected);
  onProgress(1);
  return buffer;
}

/** Check a download against its build-time manifest entry (byte size + SHA-256). */
async function verifyDownload(url, buffer, expected) {
  if (buffer.byteLength !== expected.bytes) {
    throw new Error(`${url}: downloaded ${buffer.byteLength} bytes, expected ${expected.bytes}. Please reload the page.`);
  }
  if (expected.sha256 && crypto?.subtle) {
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hex !== expected.sha256) throw new Error(`${url}: checksum mismatch. Please reload the page.`);
  }
}

/** Build-time model manifest ({file: {bytes, sha256}}); optional, so older deploys still work. */
async function loadManifest() {
  try {
    const res = await fetch("models/manifest.json", { cache: "no-cache" });
    return res.ok ? await res.json() : {};
  } catch {
    return {};
  }
}

async function createSession(buffer) {
  const hasWebGPU = typeof navigator !== "undefined" && "gpu" in navigator;
  if (hasWebGPU) {
    try {
      const s = await ort.InferenceSession.create(buffer, { executionProviders: ["webgpu"] });
      backend = "WebGPU";
      return s;
    } catch (e) { console.warn("WebGPU unavailable, falling back to WebAssembly:", e); }
  }
  backend = "WebAssembly (CPU)";
  return ort.InferenceSession.create(buffer, { executionProviders: ["wasm"] });
}

async function loadModels() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  const weights = { wild: 0.78, person: 0.22 }; // rough share of the total download
  let pWild = 0, pPerson = 0;
  const update = () => { ui.progress.style.width = `${Math.round((pWild * weights.wild + pPerson * weights.person) * 100)}%`; };

  ui.loadText.textContent = "Downloading AI models…";
  const manifest = await loadManifest();
  // Version the URL by content hash: browsers keep caching a model until it actually changes.
  const modelUrl = (file) => {
    const sha = manifest[file]?.sha256;
    return sha ? `models/${file}?v=${sha.slice(0, 12)}` : `models/${file}`;
  };
  const [wildBuf, personBuf] = await Promise.all([
    fetchWithProgress(modelUrl("wildlife.onnx"), (p) => { pWild = p; update(); }, manifest["wildlife.onnx"]),
    fetchWithProgress(modelUrl("person.onnx"), (p) => { pPerson = p; update(); }, manifest["person.onnx"]),
  ]);
  ui.loadText.textContent = "Starting inference engine…";
  wildSession = await createSession(wildBuf);
  personSession = await createSession(personBuf);

  // warm-up run so the first real frame is not slow
  const dummy = new ort.Tensor("float32", new Float32Array(3 * INPUT_SIZE * INPUT_SIZE), [1, 3, INPUT_SIZE, INPUT_SIZE]);
  await wildSession.run({ [wildSession.inputNames[0]]: dummy });
  await personSession.run({ [personSession.inputNames[0]]: dummy });

  ui.backend.textContent = backend;
  ui.loadText.textContent = "Ready. Start the camera or upload an image or video.";
  ui.loadSub.textContent = "Your camera feed is processed on this device and never uploaded.";
  ui.progress.parentElement.style.display = "none";
  ui.status.textContent = "Ready";
  [ui.btnCamera, ui.btnSample].forEach((b) => (b.disabled = false));
}

// ------------------------------------------------------------------ pre/post-processing
function preprocess(source, w, h) {
  const r = Math.min(INPUT_SIZE / w, INPUT_SIZE / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const padX = (INPUT_SIZE - nw) / 2, padY = (INPUT_SIZE - nh) / 2;
  prepCtx.fillStyle = "rgb(114,114,114)";
  prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  prepCtx.drawImage(source, 0, 0, w, h, padX, padY, nw, nh);
  const { data } = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const area = INPUT_SIZE * INPUT_SIZE;
  const chw = new Float32Array(3 * area);
  for (let i = 0, p = 0; i < area; i++, p += 4) {
    chw[i] = data[p] / 255;
    chw[i + area] = data[p + 1] / 255;
    chw[i + 2 * area] = data[p + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]), r, padX, padY };
}

/** Decode a YOLOv8 output [1, 4 + nc, N] into boxes in original-image pixels. */
function decode(output, meta, w, h, minScore, onlyClass = -1) {
  const [, channels, n] = output.dims;
  const d = output.data;
  const boxes = [];
  for (let i = 0; i < n; i++) {
    let cls = -1, score = 0;
    if (onlyClass >= 0) {
      cls = onlyClass; score = d[(4 + onlyClass) * n + i];
    } else {
      for (let c = 4; c < channels; c++) {
        const s = d[c * n + i];
        if (s > score) { score = s; cls = c - 4; }
      }
    }
    if (score < minScore) continue;
    const cx = d[i], cy = d[n + i], bw = d[2 * n + i], bh = d[3 * n + i];
    const x1 = Math.max(0, (cx - bw / 2 - meta.padX) / meta.r);
    const y1 = Math.max(0, (cy - bh / 2 - meta.padY) / meta.r);
    const x2 = Math.min(w, (cx + bw / 2 - meta.padX) / meta.r);
    const y2 = Math.min(h, (cy + bh / 2 - meta.padY) / meta.r);
    boxes.push({ x1, y1, x2, y2, score, cls });
  }
  return nms(boxes);
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Per-class non-maximum suppression. */
function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => k.cls !== b.cls || iou(k, b) < IOU_THRESHOLD)) keep.push(b);
  }
  return keep;
}

function zonePolygon(w, h) { return PROTECTED_ZONE.map(([x, y]) => [x * w, y * h]); }

function insidePolygon([px, py], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// ------------------------------------------------------------------ core frame processing
async function processFrame(source, w, h, singleImage) {
  const conf = +ui.sConf.value, fireConf = +ui.sFire.value, personConf = +ui.sPerson.value;
  const meta = preprocess(source, w, h);

  const wildOut = await wildSession.run({ [wildSession.inputNames[0]]: meta.tensor });
  const wild = decode(wildOut[wildSession.outputNames[0]], meta, w, h, Math.min(conf, fireConf));
  const personOut = await personSession.run({ [personSession.inputNames[0]]: meta.tensor });
  const people = decode(personOut[personSession.outputNames[0]], meta, w, h, personConf, 0);

  // draw the frame and the zone
  canvas.width = w; canvas.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  const poly = zonePolygon(w, h);
  const scale = Math.max(1, w / 900);
  if (ui.cZone.checked) {
    ctx.lineWidth = 2 * scale; ctx.strokeStyle = COLORS.red; ctx.setLineDash([10 * scale, 6 * scale]);
    ctx.beginPath(); poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `600 ${13 * scale}px system-ui`; ctx.fillStyle = COLORS.red;
    ctx.fillText("PROTECTED ZONE", poly[0][0] + 6 * scale, poly[0][1] + 18 * scale);
  }

  let fireSeen = false;
  const animals = [];
  for (const b of wild) {
    const name = WILD_CLASSES[b.cls] ?? `class ${b.cls}`;
    if (name === "fire") {
      if (b.score < fireConf) continue;
      fireSeen = true;
      drawBox(b, `FIRE ${b.score.toFixed(2)}`, COLORS.red, scale);
    } else {
      if (b.score < conf) continue;
      animals.push(name);
      drawBox(b, `${name} ${b.score.toFixed(2)}`, DANGEROUS_ANIMALS.has(name) ? COLORS.orange : COLORS.green, scale);
    }
  }

  let intruders = 0;
  for (const b of people) {
    const inside = insidePolygon([(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], poly);
    if (inside) intruders++;
    drawBox(b, `${inside ? "INTRUDER" : "person"} ${b.score.toFixed(2)}`, inside ? COLORS.red : COLORS.blue, scale);
  }

  // alerts (same priority as final_demo.py)
  fireStreak = fireSeen ? fireStreak + 1 : 0;
  const fireConfirmed = fireSeen && (singleImage || fireStreak >= FIRE_CONFIRM_FRAMES);
  const danger = [...new Set(animals.filter((a) => DANGEROUS_ANIMALS.has(a)))].sort();
  let row = 0;
  if (fireConfirmed) { drawBanner("🔥 FIRE ALERT!", row++, COLORS.red, scale); raise("fire", "🔥 Fire detected"); }
  else if (fireSeen) { drawBanner(`possible fire (${fireStreak}/${FIRE_CONFIRM_FRAMES})`, row++, COLORS.orange, scale); }
  if (danger.length) { drawBanner(`⚠️ DANGEROUS ANIMAL: ${danger.join(", ").toUpperCase()}`, row++, COLORS.orange, scale); raise("danger", `⚠️ ${danger.join(", ")}`); }
  if (intruders) { drawBanner(`🚨 INTRUSION: ${intruders} person(s) in zone`, row++, COLORS.red, scale); raise("intrusion", `🚨 ${intruders} intruder(s)`); }

  ui.count.textContent = `${animals.length} / ${people.length}`;
}

function drawBox(b, label, color, scale) {
  ctx.lineWidth = 3 * scale; ctx.strokeStyle = color;
  ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
  ctx.font = `600 ${15 * scale}px system-ui`;
  const tw = ctx.measureText(label).width, th = 20 * scale;
  const y = Math.max(b.y1, th);
  ctx.fillStyle = color; ctx.fillRect(b.x1, y - th, tw + 10 * scale, th);
  ctx.fillStyle = "#fff"; ctx.fillText(label, b.x1 + 5 * scale, y - 5 * scale);
}

function drawBanner(text, row, color, scale) {
  ctx.font = `700 ${22 * scale}px system-ui`;
  const tw = ctx.measureText(text).width, th = 34 * scale;
  const x = 12 * scale, y = 12 * scale + row * (th + 8 * scale);
  ctx.fillStyle = color; ctx.globalAlpha = 0.92;
  ctx.fillRect(x, y, tw + 24 * scale, th);
  ctx.globalAlpha = 1; ctx.fillStyle = "#fff";
  ctx.fillText(text, x + 12 * scale, y + th - 10 * scale);
}

/** Log an alert (at most once per cooldown per type) and play the alarm. */
function raise(kind, text) {
  const now = Date.now();
  if (now - (lastLogged[kind] || 0) > ALERT_COOLDOWN_MS) {
    lastLogged[kind] = now;
    const muted = ui.alerts.querySelector(".muted"); if (muted) muted.remove();
    const el = document.createElement("div");
    el.className = `alert ${kind}`;
    el.innerHTML = `<span></span><time>${new Date().toLocaleTimeString()}</time>`;
    el.firstChild.textContent = text;
    ui.alerts.prepend(el);
    while (ui.alerts.children.length > 30) ui.alerts.lastChild.remove();
  }
  if (ui.cSound.checked && now - lastAlarm > ALERT_COOLDOWN_MS) {
    lastAlarm = now;
    alarm.currentTime = 0; alarm.play().catch(() => {});
  }
}

// ------------------------------------------------------------------ sources
function stopAll() {
  running = false; loopToken++;
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.pause(); video.removeAttribute("src"); video.srcObject = null; video.load();
  ui.btnStop.disabled = true; ui.btnSwitch.disabled = true;
  ui.fps.textContent = "-";
  ui.status.textContent = "Stopped";
}

async function runVideoLoop(label) {
  running = true; fireStreak = 0;
  const token = ++loopToken;
  ui.placeholder.classList.add("hidden");
  ui.btnStop.disabled = false;
  ui.status.textContent = label;
  let last = performance.now(), ema = 0;
  while (running && token === loopToken) {
    if (video.readyState >= 2 && video.videoWidth) {
      await processFrame(video, video.videoWidth, video.videoHeight, false);
      const now = performance.now(), dt = now - last; last = now;
      ema = ema ? ema * 0.9 + dt * 0.1 : dt;
      ui.fps.textContent = `${(1000 / ema).toFixed(1)} FPS`;
    }
    if (video.ended) { ui.status.textContent = "Video finished"; running = false; break; }
    await new Promise(requestAnimationFrame);
  }
}

async function startCamera() {
  stopAll();
  if (!navigator.mediaDevices?.getUserMedia) {
    alert("Camera access is not supported in this browser (it needs HTTPS and a modern browser)."); return;
  }
  try {
    ui.status.textContent = "Requesting camera…";
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    ui.status.textContent = "Camera blocked";
    alert(`Could not open the camera: ${e.message}\n\nAllow camera access in your browser and try again, or upload an image or video instead.`);
    return;
  }
  video.srcObject = stream;
  await video.play();
  alarm.load(); // unlock audio playback on this user gesture
  ui.btnSwitch.disabled = false;
  runVideoLoop("Live camera");
}

async function showImage(img) {
  stopAll();
  ui.placeholder.classList.add("hidden");
  fireStreak = 0;
  const t0 = performance.now();
  await processFrame(img, img.naturalWidth, img.naturalHeight, true);
  ui.fps.textContent = `${Math.round(performance.now() - t0)} ms`;
  ui.status.textContent = "Image analysed";
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image"));
    img.src = src;
  });
}

// ------------------------------------------------------------------ wiring
ui.btnCamera.onclick = startCamera;
ui.btnStop.onclick = stopAll;
ui.btnSwitch.onclick = () => { facingMode = facingMode === "user" ? "environment" : "user"; startCamera(); };
ui.btnSample.onclick = async () => showImage(await loadImage("sample.png"));

ui.fileInput.onchange = async () => {
  const file = ui.fileInput.files[0];
  ui.fileInput.value = "";
  if (!file) return;
  if (!wildSession) { alert("Models are still loading, please wait a moment."); return; }
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("image/")) {
    await showImage(await loadImage(url));
  } else if (file.type.startsWith("video/")) {
    stopAll();
    video.src = url; video.loop = false;
    await video.play();
    runVideoLoop(`Video: ${file.name}`);
  }
};

for (const [s, o] of [[ui.sConf, ui.oConf], [ui.sFire, ui.oFire], [ui.sPerson, ui.oPerson]]) {
  s.oninput = () => (o.textContent = (+s.value).toFixed(2));
}

loadModels().catch((e) => {
  console.error(e);
  ui.loadText.textContent = "Failed to load the AI models.";
  ui.loadSub.textContent = e.message;
  ui.status.textContent = "Error";
});
