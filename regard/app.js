// app.js — caméra, suivi du visage, calibration et affichage.
// Le calcul lui-même est dans gaze-core.js.

import {
  extractFeatures, calibrate, predict, FixationFilter, pickZone, BlinkGate,
  CALIB_TARGETS, suggestGrid,
} from './gaze-core.js';

const qs = new URLSearchParams(location.search);
const SIM = qs.has('sim');                 // visage simulé, sans caméra (tests)
const LOCAL = qs.get('mp') === 'local';    // copies locales du suivi (tests)
const FORCE_CPU = qs.has('cpu');

const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Taille approximative d'un pixel CSS sur un téléphone Android (base 160 points par pouce).
// Le halo dessiné à l'écran, lui, a la vraie taille ; les centimètres sont indicatifs.
const CM_PER_PX = 0.0159;

// Durées de la calibration, par cible (ms).
const T = { move: 400, settle: 600, collect: 900, collectMax: 2600, firstExtra: 900, minSamples: 10 };

const $ = (id) => document.getElementById(id);
const video = $('cam');
const el = {
  home: $('home'), preview: $('preview'), calib: $('calib'), live: $('live'),
  btnStart: $('btnStart'), homeMsg: $('homeMsg'),
  pv: $('pv'), eyes: $('eyes'), pvStatus: $('pvStatus'), btnCalib: $('btnCalib'), btnCam: $('btnCam'),
  dot: $('dot'), calibInfo: $('calibInfo'), calibMsg: $('calibMsg'), calibCount: $('calibCount'),
  calibFail: $('calibFail'), calibFailMsg: $('calibFailMsg'), btnRetry: $('btnRetry'), btnBack: $('btnBack'),
  stage: $('stage'), chipPoint: $('chipPoint'), chipZones: $('chipZones'), carte: $('carte'),
  errMain: $('errMain'), errSub: $('errSub'), gridLabel: $('gridLabel'), zonesSub: $('zonesSub'), stats: $('stats'),
  banner: $('banner'), bannerMsg: $('bannerMsg'), bannerBtn: $('bannerBtn'), bar: $('bar'), btnRecal: $('btnRecal'),
};

const COLOR = { encre: '#1d1b16', regard: '#d9482b', filet: 'rgba(29,27,22,.16)', gris: '#6b6557' };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fr = (n, d = 1) => n.toFixed(d).replace('.', ',');

// État général
const S = {
  screen: 'home', fps: 0, lastFrameAt: 0, lastFaceAt: -1e9,
  m: null, eyesOpen: true, delegate: '', frameW: 0, frameH: 0, statusAt: 0, detectErrors: 0,
};
// Calibration en cours
const C = { active: false, idx: -1, phase: '', t0: 0, tc: 0, n: 0, ring: false, lost: false, samples: [], pts: [], vw: 0, vh: 0 };
// Regard en direct
const G = {
  cal: null, vw: 0, vh: 0, filter: null, gaze: null, raw: null, mode: 'point',
  presets: [], preset: 0, zone: -1, zoneSince: 0, lit: new Set(),
};
let blink = new BlinkGate();
window.__regard = { S, C, G };

function show(name) {
  S.screen = name;
  for (const k of ['home', 'preview', 'calib', 'live']) el[k].hidden = k !== name;
}

// ---------------------------------------------------------------------------
// Suivi du visage (MediaPipe Face Landmarker) ou visage simulé
// ---------------------------------------------------------------------------
let vision = null, fileset = null, landmarker = null, sim = null, trackerReady = null;

function modelUrl() {
  return LOCAL ? new URL('./vendor/face_landmarker.task', location.href).href : MODEL;
}

async function makeLandmarker(delegate) {
  const opts = (d) => ({
    baseOptions: { modelAssetPath: modelUrl(), delegate: d },
    runningMode: 'VIDEO', numFaces: 1,
  });
  try {
    landmarker = await vision.FaceLandmarker.createFromOptions(fileset, opts(delegate));
    S.delegate = delegate;
  } catch (e) {
    if (delegate !== 'GPU') throw e;
    landmarker = await vision.FaceLandmarker.createFromOptions(fileset, opts('CPU'));
    S.delegate = 'CPU';
  }
}

function loadTracker() {
  if (trackerReady) return trackerReady;
  trackerReady = (async () => {
    if (SIM) {
      const { SimFace } = await import('./sim.js');
      sim = new SimFace({ seed: 42, vw: innerWidth, vh: innerHeight, camY: -30 });
      S.delegate = 'simulation';
      return;
    }
    const base = LOCAL ? new URL('./vendor/tasks-vision', location.href).href : CDN;
    vision = await import(base + '/vision_bundle.mjs');
    fileset = await vision.FilesetResolver.forVisionTasks(base + '/wasm');
    await makeLandmarker(FORCE_CPU ? 'CPU' : 'GPU');
  })();
  trackerReady.catch(() => { trackerReady = null; });
  return trackerReady;
}

async function onDetectError(e) {
  // Si le calcul sur la carte graphique échoue en route, on repasse une fois sur le processeur.
  S.detectErrors++;
  if (S.delegate === 'GPU' && S.detectErrors === 3) {
    const old = landmarker; landmarker = null;
    try { old.close(); } catch { /* déjà fermé */ }
    try { await makeLandmarker('CPU'); } catch (err) { console.error(err); }
  } else if (S.detectErrors < 3) {
    console.warn('detectForVideo', e);
  }
}

// ---------------------------------------------------------------------------
// Caméra
// ---------------------------------------------------------------------------
let stream = null, cams = [], camIndex = -1;

function stopCamera() {
  if (stream) for (const t of stream.getTracks()) t.stop();
  stream = null;
}

async function openCamera(deviceId) {
  stopCamera();
  const base = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
  const constraints = deviceId ? { ...base, deviceId: { exact: deviceId } } : { ...base, facingMode: 'user' };
  stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: constraints });
  video.srcObject = stream;
  await video.play();
  const all = await navigator.mediaDevices.enumerateDevices();
  cams = all.filter((d) => d.kind === 'videoinput');
  const cur = stream.getVideoTracks()[0].getSettings().deviceId;
  camIndex = Math.max(0, cams.findIndex((c) => c.deviceId === cur));
  el.btnCam.hidden = cams.length < 2;
  if (cams.length > 1) el.btnCam.textContent = `Changer de caméra · ${camIndex + 1} sur ${cams.length}`;
}

function explain(e) {
  const name = e && e.name;
  if (name === 'InsecureContext') return 'La caméra demande une adresse https : ouvre la page par son adresse https.';
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'Caméra refusée. Autorise-la pour ce site (cadenas à côté de l\'adresse), puis réessaie.';
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'Aucune caméra trouvée sur cet appareil.';
  if (name === 'NotReadableError' || name === 'AbortError') return 'La caméra est occupée par une autre application. Ferme-la, puis réessaie.';
  const detail = e ? ` (${String(e.message || e).slice(0, 90)})` : '';
  return 'Le suivi du visage ne s\'est pas chargé. Vérifie la connexion, puis réessaie.' + detail;
}

// ---------------------------------------------------------------------------
// Boucle principale : une analyse par nouvelle image de la caméra
// ---------------------------------------------------------------------------
const pointer = { x: innerWidth / 2, y: innerHeight / 2 };
for (const ev of ['pointermove', 'pointerdown']) {
  addEventListener(ev, (e) => { pointer.x = e.clientX; pointer.y = e.clientY; }, { passive: true });
}

const vfc = { count: 0, seen: 0, at: 0 };
function armFrameSignal() {
  if (!video.requestVideoFrameCallback) return;
  video.requestVideoFrameCallback(() => { vfc.count++; vfc.at = performance.now(); armFrameSignal(); });
}
armFrameSignal();

function simGaze(now) {
  // En simulation, « le regard » suit la cible pendant la calibration (avec le temps
  // de réaction d'un œil), puis le doigt ou la souris.
  if (S.screen === 'calib' && C.active && C.idx >= 0) {
    if (C.idx > 0 && now - C.t0 < 250) return C.pts[C.idx - 1];
    return C.pts[C.idx];
  }
  return [pointer.x, pointer.y];
}

function tick(now) {
  requestAnimationFrame(tick);
  let lm = null, W = 480, H = 640, fresh = false;
  if (SIM) {
    if (sim && now - S.lastFrameAt >= 33) {
      fresh = true;
      sim.setViewport(innerWidth, innerHeight);
      const g = simGaze(now);
      lm = sim.frame(g[0], g[1]);
    }
  } else if (landmarker && video.readyState >= 2 && video.videoWidth) {
    // Une analyse par image de la caméra, pas par rafraîchissement de l'écran :
    // le navigateur signale chaque nouvelle image ; à défaut, on se cale sur ~30 par seconde.
    const signalled = vfc.at && now - vfc.at < 400;
    const isNew = signalled ? vfc.count !== vfc.seen : now - S.lastFrameAt >= 30;
    if (isNew) {
      vfc.seen = vfc.count;
      fresh = true; W = video.videoWidth; H = video.videoHeight;
      try {
        const r = landmarker.detectForVideo(video, now);
        lm = (r.faceLandmarks && r.faceLandmarks[0]) || null;
      } catch (e) { onDetectError(e); }
    }
  }
  if (fresh) onFrame(lm, W, H, now);
  if (S.screen === 'live') drawLive(now);
  else if (S.screen === 'calib' && C.active && S.lastFrameAt && now - S.lastFrameAt > 2500) {
    el.calibMsg.textContent = 'La caméra ne répond plus…';
  }
}

function onFrame(lm, W, H, now) {
  if (S.lastFrameAt) {
    const inst = 1000 / Math.max(1, now - S.lastFrameAt);
    S.fps = S.fps ? S.fps * 0.9 + inst * 0.1 : inst;
  }
  S.lastFrameAt = now; S.frameW = W; S.frameH = H;
  const m = lm ? extractFeatures(lm, W, H) : null;
  S.m = m;
  if (m) { S.lastFaceAt = now; S.eyesOpen = blink.update(m.open); }
  if (S.screen === 'preview') drawPreview(m, W, H, now);
  else if (S.screen === 'calib') calibStep(m, now);
  else if (S.screen === 'live') liveStep(m, now);
}

// ---------------------------------------------------------------------------
// Aperçu : la caméra en miroir, et un gros plan des yeux pour juger le suivi
// ---------------------------------------------------------------------------
function drawEye(ctx, e, k, ox, oy, lw) {
  const X = (p) => (p[0] - ox) * k, Y = (p) => (p[1] - oy) * k;
  ctx.lineWidth = lw; ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(255,255,255,.9)';
  ctx.beginPath(); ctx.moveTo(X(e.a), Y(e.a)); ctx.lineTo(X(e.b), Y(e.b)); ctx.stroke();
  ctx.strokeStyle = COLOR.regard;
  ctx.beginPath(); ctx.arc(X(e.iris), Y(e.iris), e.w * 0.2 * k, 0, 6.2832); ctx.stroke();
  ctx.fillStyle = COLOR.regard;
  ctx.beginPath(); ctx.arc(X(e.iris), Y(e.iris), lw * 1.1, 0, 6.2832); ctx.fill();
}

function drawPreview(m, W, H, now) {
  const pv = el.pv, ey = el.eyes;
  const ph = Math.round(360 * H / W);
  if (pv.height !== ph) {
    pv.height = ph;
    pv.style.aspectRatio = `${W} / ${H}`;
    pv.style.width = `min(100%, calc(44vh * ${(W / H).toFixed(4)}))`;
  }
  const ctx = pv.getContext('2d');
  const cw = pv.width, ch = pv.height;
  ctx.save();
  ctx.translate(cw, 0); ctx.scale(-1, 1); // miroir, comme un selfie
  if (SIM) { ctx.fillStyle = '#d6cfbd'; ctx.fillRect(0, 0, cw, ch); } else ctx.drawImage(video, 0, 0, cw, ch);
  if (m) for (const e of m.eyes) drawEye(ctx, e, cw / W, 0, 0, 1.5);
  ctx.restore();

  const ectx = ey.getContext('2d');
  const ew = ey.width, eh = ey.height;
  ectx.fillStyle = '#e7e0cf'; ectx.fillRect(0, 0, ew, eh);
  if (m) {
    const xs = [m.eyes[0].a[0], m.eyes[0].b[0], m.eyes[1].a[0], m.eyes[1].b[0]];
    const ys = [m.eyes[0].a[1], m.eyes[0].b[1], m.eyes[1].a[1], m.eyes[1].b[1]];
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const cy = ys.reduce((a, b) => a + b, 0) / 4;
    const sw = (maxX - minX) * 1.45, sh = sw * eh / ew;
    const sx = (minX + maxX) / 2 - sw / 2, sy = cy - sh / 2;
    const k = ew / sw;
    ectx.save();
    ectx.translate(ew, 0); ectx.scale(-1, 1);
    if (!SIM) ectx.drawImage(video, sx, sy, sw, sh, 0, 0, ew, eh);
    for (const e of m.eyes) drawEye(ectx, e, k, sx, sy, 2.5);
    ectx.restore();
  }

  if (now - S.statusAt > 250) {
    S.statusAt = now;
    const seen = !!m && now - S.lastFaceAt < 500;
    let txt, ok = false;
    if (!seen) {
      txt = cams.length > 1 ? 'Je cherche ton visage… S\'il n\'apparaît pas, change de caméra.' : 'Je cherche ton visage…';
    } else if (m.eyeW < 30) {
      txt = 'Rapproche-toi un peu : tes yeux sont petits dans l\'image.';
    } else {
      ok = true;
      txt = `Visage et iris suivis · ${Math.round(S.fps)} images/s`;
    }
    el.pvStatus.textContent = txt;
    el.pvStatus.classList.toggle('ok', ok);
    el.btnCalib.disabled = !seen;
  }
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------
async function goFullscreen() {
  try {
    const root = document.documentElement;
    if (!document.fullscreenElement && root.requestFullscreen) await root.requestFullscreen({ navigationUI: 'hide' });
  } catch { /* plein écran refusé : on continue dans la fenêtre */ }
}

let calibRun = 0;
async function startCalibration() {
  const run = ++calibRun;
  C.active = false;
  hideBanner();
  el.calibFail.hidden = true; el.dot.hidden = false; el.calibInfo.hidden = false;
  el.calibMsg.textContent = 'Fixe le point'; el.calibCount.textContent = '';
  el.dot.classList.remove('go');
  el.dot.style.transform = `translate(${innerWidth / 2}px, ${innerHeight / 2}px)`;
  show('calib');
  await goFullscreen();   // appelé dans le geste de l'utilisateur
  await sleep(450);       // le temps que la fenêtre prenne sa taille plein écran
  if (run !== calibRun) return;
  C.vw = innerWidth; C.vh = innerHeight;
  C.pts = CALIB_TARGETS.map(([fx, fy]) => [Math.round(fx * C.vw), Math.round(fy * C.vh)]);
  C.samples = []; C.idx = -1; C.lost = false; C.active = true;
  blink = new BlinkGate();
  nextTarget(performance.now());
}

function armTarget(now) {
  const [x, y] = C.pts[C.idx];
  el.dot.classList.remove('go');
  el.dot.style.transform = `translate(${x}px, ${y}px)`;
  const extra = C.idx === 0 ? T.firstExtra : 0;
  el.dot.style.setProperty('--duree', `${T.settle + extra + T.collect}ms`);
  C.phase = 'move'; C.t0 = now; C.n = 0; C.ring = false; C.extra = extra;
  el.calibCount.textContent = `${C.idx + 1} / ${C.pts.length}`;
  if (C.idx > 0 && !C.lost) el.calibMsg.textContent = '';
}

function nextTarget(now) {
  C.idx++;
  if (C.idx >= C.pts.length) { C.active = false; finishCalibration(); return; }
  armTarget(now);
}

function calibStep(m, now) {
  if (!C.active) return;
  if (!m) {
    if (now - S.lastFaceAt > 800 && !C.lost) { C.lost = true; el.calibMsg.textContent = 'Je ne vois plus tes yeux'; }
    if (C.lost) return;
  } else if (C.lost) {
    // Le visage est revenu : on reprend la cible en cours depuis le début.
    C.lost = false; el.calibMsg.textContent = 'Fixe le point';
    C.samples = C.samples.filter((s) => s.g !== C.idx);
    armTarget(now);
    return;
  }
  const t = now - C.t0;
  if (C.phase === 'move') {
    if (t >= T.move && !C.ring) { C.ring = true; void el.dot.offsetWidth; el.dot.classList.add('go'); }
    if (t >= T.move + T.settle + C.extra) { C.phase = 'collect'; C.tc = now; }
    return;
  }
  if (m && S.eyesOpen) {
    const [x, y] = C.pts[C.idx];
    C.samples.push({ f: m.f, x, y, g: C.idx });
    C.n++;
  }
  const tc = now - C.tc;
  if ((tc >= T.collect && C.n >= T.minSamples) || tc >= T.collectMax) nextTarget(now);
}

function finishCalibration() {
  const res = calibrate(C.samples);
  if (!res.ok) {
    el.dot.hidden = true; el.calibInfo.hidden = true; el.calibFail.hidden = false;
    el.calibFailMsg.textContent = `Je n'ai bien vu tes yeux que sur ${res.nTargets} points sur ${C.pts.length}. Plus de lumière sur ton visage, le téléphone un peu plus près, et on recommence.`;
    return;
  }
  G.cal = res; G.vw = C.vw; G.vh = C.vh;
  G.filter = new FixationFilter({ radius: clamp(2.5 * res.jitter, 36, 0.22 * Math.min(C.vw, C.vh)) });
  G.gaze = null; G.raw = null;
  setupGrid();
  renderResult();
  setMode('point');
  show('live');
}

// ---------------------------------------------------------------------------
// En direct
// ---------------------------------------------------------------------------
function liveStep(m, now) {
  if (!G.cal || !m || !S.eyesOpen) return; // clignement ou visage perdu : le point reste où il était
  const p = predict(G.cal.model, m.f);
  G.raw = p;
  const q = G.filter.push(p[0], p[1], now / 1000);
  G.gaze = [clamp(q[0], 0, G.vw), clamp(q[1], 0, G.vh)];
}

function gridPresets(w, h) {
  return w / h > 0.8
    ? [[2, 2], [3, 2], [3, 3], [4, 3], [4, 4], [5, 4], [6, 5]]
    : [[2, 2], [2, 3], [3, 4], [3, 5], [4, 6], [5, 8]];
}

function zonesHeight() { return innerHeight - el.bar.offsetHeight; }

function setupGrid() {
  const h = G.vh - (el.bar.offsetHeight || 67);
  G.presets = gridPresets(G.vw, h);
  const s = suggestGrid(G.cal.cvErr, G.vw, h);
  let pick = 0;
  G.presets.forEach(([c, r], i) => { if (c <= s.cols && r <= s.rows) pick = i; });
  setPreset(pick);
}

function setPreset(i) {
  G.preset = clamp(i, 0, G.presets.length - 1);
  G.zone = -1; G.lit.clear();
  const [c, r] = G.presets[G.preset];
  el.gridLabel.textContent = `${c} × ${r}`;
  updateZonesSub();
}

function updateZonesSub() {
  const [c, r] = G.presets[G.preset];
  const n = c * r, k = G.lit.size;
  el.zonesSub.textContent = k === 0 ? 'Regarde une case pour l\'allumer.'
    : k < n ? `${k} sur ${n} allumées · touche l'écran pour éteindre`
    : 'Tout est allumé. Essaie avec plus de cases.';
}

function setMode(mode) {
  G.mode = mode;
  for (const b of el.bar.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
  el.chipPoint.hidden = mode !== 'point';
  el.chipZones.hidden = mode !== 'zones';
  el.carte.hidden = mode !== 'carte';
  $('chip').classList.toggle('bas', mode === 'carte');
  el.live.classList.toggle('carte', mode === 'carte');
  G.zone = -1;
  if (mode === 'carte') renderStats();
}

function renderResult() {
  const cmv = G.cal.cvErr * CM_PER_PX;
  el.errMain.textContent = `Précision estimée ≈ ${fr(cmv)} cm`;
  const verdict = cmv <= 1 ? 'Très net : tu peux viser de petites zones.'
    : cmv <= 2 ? 'Net : bon pour des zones et de gros boutons.'
    : cmv <= 3.5 ? 'Flou mais utilisable : vise de grandes zones.'
    : 'Trop flou ici : plus de lumière, téléphone plus près et stable, puis recalibre.';
  el.errSub.textContent = `Le halo rouge a cette taille. ${verdict}`;
}

function renderStats() {
  const c = G.cal;
  const lines = [
    `≈ ${fr(c.cvErr * CM_PER_PX)} cm · ${Math.round(c.cvErr)} px · ${Math.round(100 * c.cvErr / G.vw)} % de la largeur`,
    `tremblement ≈ ${fr(c.jitter * CM_PER_PX)} cm · modèle « ${c.setName} » · ${c.nSamples} images · ${Math.round(S.fps)} images/s · ${S.delegate} · ${S.frameW}×${S.frameH}`,
  ];
  el.stats.replaceChildren(...lines.map((t) => {
    const d = document.createElement('div'); d.textContent = t; return d;
  }));
}

function drawLive(now) {
  const cv = el.stage;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = innerWidth, h = innerHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!G.cal) return;
  const lost = now - S.lastFaceAt > 900;

  if (G.mode === 'zones') drawZones(ctx, now, w);
  if (G.mode === 'carte') drawCarte(ctx);

  if (G.gaze && G.mode !== 'carte') {
    const [x, y] = G.gaze;
    ctx.globalAlpha = lost ? 0.35 : 1;
    if (G.mode === 'point') {
      const R = clamp(G.cal.cvErr, 16, 0.3 * Math.min(w, h));
      ctx.fillStyle = 'rgba(217,72,43,.16)';
      ctx.beginPath(); ctx.arc(x, y, R, 0, 6.2832); ctx.fill();
      ctx.strokeStyle = COLOR.regard; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(x, y, R, 0, 6.2832); ctx.stroke();
    }
    ctx.fillStyle = COLOR.regard;
    ctx.beginPath(); ctx.arc(x, y, G.mode === 'point' ? 7 : 5, 0, 6.2832); ctx.fill();
    ctx.globalAlpha = 1;
  }
  if (lost) {
    ctx.fillStyle = COLOR.encre; ctx.font = '600 17px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('Je ne vois plus tes yeux', w / 2, h / 2);
  }
}

function drawZones(ctx, now, w) {
  const H = zonesHeight();
  const [cols, rows] = G.presets[G.preset];
  const cw = w / cols, ch = H / rows;
  if (G.gaze) {
    const z = pickZone(G.zone, G.gaze[0], Math.min(G.gaze[1], H - 1), cols, rows, w, H);
    if (z !== G.zone) { G.zone = z; G.zoneSince = now; }
  }
  const dwell = G.zone >= 0 ? Math.min(1, (now - G.zoneSince) / 800) : 0;
  if (dwell >= 1 && !G.lit.has(G.zone)) { G.lit.add(G.zone); updateZonesSub(); }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const z = r * cols + c, x = c * cw, y = r * ch;
      if (G.lit.has(z)) { ctx.fillStyle = 'rgba(29,27,22,.10)'; ctx.fillRect(x, y, cw, ch); }
      if (z === G.zone) {
        ctx.fillStyle = `rgba(217,72,43,${0.14 + 0.2 * dwell})`; ctx.fillRect(x, y, cw, ch);
        ctx.fillStyle = COLOR.regard; ctx.fillRect(x, y + ch - 5, cw * dwell, 5); // jauge de fixation
      }
    }
  }
  ctx.strokeStyle = COLOR.filet; ctx.lineWidth = 1;
  ctx.beginPath();
  for (let c = 1; c < cols; c++) { ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, H); }
  for (let r = 1; r < rows; r++) { ctx.moveTo(0, r * ch); ctx.lineTo(w, r * ch); }
  ctx.stroke();
}

function drawCarte(ctx) {
  for (const t of G.cal.perTarget) {
    ctx.strokeStyle = COLOR.regard; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(t.x, t.y); ctx.lineTo(t.px, t.py); ctx.stroke();
    ctx.fillStyle = COLOR.regard;
    ctx.beginPath(); ctx.arc(t.px, t.py, 4, 0, 6.2832); ctx.fill();
    ctx.strokeStyle = COLOR.encre; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(t.x - 6, t.y); ctx.lineTo(t.x + 6, t.y); ctx.moveTo(t.x, t.y - 6); ctx.lineTo(t.x, t.y + 6); ctx.stroke();
  }
}

// ---------------------------------------------------------------------------
// Changement de taille d'écran : le repère appris ne vaut que pour la fenêtre calibrée
// ---------------------------------------------------------------------------
function showBanner(msg) { el.bannerMsg.textContent = msg; el.banner.hidden = false; }
function hideBanner() { el.banner.hidden = true; }

let resizeTimer = 0;
addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    const changed = (vw, vh) => Math.abs(innerWidth - vw) > 0.03 * vw || Math.abs(innerHeight - vh) > 0.03 * vh;
    if (S.screen === 'calib' && C.active && changed(C.vw, C.vh)) startCalibration();
    else if (S.screen === 'live' && G.cal) {
      if (changed(G.vw, G.vh)) showBanner('L\'écran a changé de taille : le repère n\'est plus bon.');
      else hideBanner();
    }
  }, 300);
});

// ---------------------------------------------------------------------------
// Écran allumé pendant le test
// ---------------------------------------------------------------------------
async function keepAwake() {
  try { if (navigator.wakeLock) await navigator.wakeLock.request('screen'); } catch { /* sans importance */ }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && S.screen !== 'home') keepAwake();
});
addEventListener('pagehide', stopCamera);

// ---------------------------------------------------------------------------
// Boutons
// ---------------------------------------------------------------------------
function homeMsg(text, isErr = false) {
  el.homeMsg.textContent = text;
  el.homeMsg.classList.toggle('err', isErr);
}

el.btnStart.addEventListener('click', async () => {
  el.btnStart.disabled = true;
  try {
    if (!SIM) {
      if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw Object.assign(new Error('contexte non sécurisé'), { name: 'InsecureContext' });
      }
      homeMsg('Ouverture de la caméra…');
      await openCamera();
    }
    homeMsg('Chargement du suivi du visage…');
    await loadTracker();
    homeMsg('');
    keepAwake();
    show('preview');
  } catch (e) {
    console.error(e);
    if (e && !['NotAllowedError', 'SecurityError'].includes(e.name)) stopCamera();
    homeMsg(explain(e), true);
    el.btnStart.textContent = 'Réessayer';
  }
  el.btnStart.disabled = false;
});

el.btnCam.addEventListener('click', async () => {
  if (cams.length < 2) return;
  el.btnCam.disabled = true;
  try {
    await openCamera(cams[(camIndex + 1) % cams.length].deviceId);
    blink = new BlinkGate();
  } catch (e) {
    el.pvStatus.textContent = explain(e);
  }
  el.btnCam.disabled = false;
});

el.btnCalib.addEventListener('click', startCalibration);
el.btnRetry.addEventListener('click', startCalibration);
el.btnRecal.addEventListener('click', startCalibration);
el.bannerBtn.addEventListener('click', startCalibration);
el.btnBack.addEventListener('click', () => show('preview'));
for (const b of el.bar.querySelectorAll('[data-mode]')) b.addEventListener('click', () => setMode(b.dataset.mode));
$('gridLess').addEventListener('click', () => setPreset(G.preset - 1));
$('gridMore').addEventListener('click', () => setPreset(G.preset + 1));
el.stage.addEventListener('pointerdown', () => {
  if (G.mode === 'zones' && G.lit.size) { G.lit.clear(); G.zone = -1; updateZonesSub(); }
});

// Le suivi se charge en arrière-plan dès l'ouverture, pour être prêt au premier clic.
loadTracker().catch(() => {});
requestAnimationFrame(tick);
