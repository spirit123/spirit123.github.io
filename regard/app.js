// app.js — caméra, suivi du visage, calibration et affichage.
// Le calcul lui-même est dans gaze-core.js.

import {
  extractFeatures, calibrate, calibrateQuick, predict, FixationFilter, pickZone, BlinkGate,
  CALIB_TARGETS, QUICK_TARGETS, suggestGrid, median, distanceCm, poseOf, poseChange, blendModel,
  PURSUIT_LAG, N_DIRECT, CONTROL_TARGETS, controlError,
} from './gaze-core.js?v=16';

// Numéro de version de la page, affiché dans le coin de chaque écran. À chaque mise en ligne, ce nombre, version.json
// et les « ?v= » des fichiers avancent ensemble (tests/core.test.mjs le vérifie) : une adresse neuve oblige le navigateur
// à reprendre les fichiers au lieu de ressortir ceux qu'il avait gardés.
const VERSION = 16;

const qs = new URLSearchParams(location.search);
const SIM = qs.has('sim');                 // visage simulé, sans caméra (tests)
const LOCAL = qs.get('mp') === 'local';    // copies locales du suivi (tests)
const FORCE_CPU = qs.has('cpu');

const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Taille approximative d'un pixel CSS : environ 0,016 cm sur un téléphone, un peu plus sur un grand écran
// (tablette, téléphone déplié). Le halo dessiné à l'écran, lui, a la vraie taille ; les centimètres sont indicatifs.
const CM_PER_PX = Math.min(screen.width, screen.height) >= 600 ? 0.0185 : 0.0159;
// Distance (cm, estimée d'après la taille de l'iris). Mesuré sur de vraies séances : entre 30 et 50 cm,
// l'erreur à l'écran reste la même. On signale seulement le trop près.
const DIST = { near: 24 };

// Durées de la calibration, par cible (ms).
const T = { move: 400, settle: 600, collect: 900, collectMax: 2600, firstExtra: 900, minSamples: 10 };

const $ = (id) => document.getElementById(id);
const video = $('cam');
const el = {
  home: $('home'), preview: $('preview'), calib: $('calib'), live: $('live'), mesures: $('mesures'),
  btnStart: $('btnStart'), homeMsg: $('homeMsg'),
  pv: $('pv'), eyes: $('eyes'), pvStatus: $('pvStatus'), btnCalib: $('btnCalib'), btnSeance: $('btnSeance'), btnCam: $('btnCam'),
  dot: $('dot'), calibInfo: $('calibInfo'), calibMsg: $('calibMsg'), calibCount: $('calibCount'),
  calibFail: $('calibFail'), calibFailMsg: $('calibFailMsg'), btnRetry: $('btnRetry'), btnBack: $('btnBack'),
  calibCard: $('calibCard'), cardStep: $('cardStep'), cardText: $('cardText'),
  mesInfo: $('mesInfo'), mesMsg: $('mesMsg'), mesText: $('mesText'), btnZip: $('btnZip'), btnCopy: $('btnCopy'),
  btnMesSeance: $('btnMesSeance'), btnMesBack: $('btnMesBack'), btnMesures: $('btnMesures'),
  optYeux: $('optYeux'), mesFine: $('mesFine'),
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
  raw: null, // dernière sortie brute du suivi : repères, matrice de pose, expressions
  dist: 0,   // distance yeux-caméra lissée (cm)
  flip: false, // image de la caméra retournée de 180° avant l'analyse (téléphone tenu tête en bas)
  flipBy: '',  // qui l'a décidé en dernier : 'capteur' (inclinaison du téléphone) ou 'lien' (la personne)
};
// Capteur d'inclinaison du téléphone (voir onTilt) : dernières valeurs, sens retenu, et choix manuel de la personne.
const TILT = { beta: null, gamma: null, events: 0, cand: null, timer: 0, down: null, side: '', manual: false };
let flipBusy = false;
// Calibration en cours
// samples : images des points fixes ; pursuit : images du point mobile, avec la position du point au moment où l'œil la
// voyait ; control : images des points du contrôle. pts : les points à fixer en ce moment (calPts pour la calibration,
// ctrlPts pour le contrôle) ; into : la liste où vont leurs images ; done : ce qui suit le dernier point.
const C = { active: false, idx: -1, phase: '', t0: 0, tc: 0, n: 0, ring: false, lost: false, samples: [], pursuit: [], control: [], pts: [], calPts: [], ctrlPts: [], into: 'samples', done: null, vw: 0, vh: 0 };
// Séance : enchaînement des exercices. kind : 'calib' (13 points, puis point mobile), 'seance' (les mêmes, puis le
// contrôle et la tête, le tout enregistré) ou 'rapide' (5 points).
const SEQ = { kind: 'calib', stage: 'idle', run: 0 };
const P = { t0: 0, lead: 1000, dur: 20000, cx: 0, cy: 0, ax: 0, ay: 0 }; // poursuite : le point parcourt l'écran
const WG = { t0: 0, dur: 8000 };                                         // tête : le point reste au centre
// Enregistrement brut de la dernière séance, pour l'analyse hors ligne
const REC = { kind: '', t0: 0, startedAt: '', frames: [], bsIdx: null, withEyes: false, eyes: [], skip: [0, 0, 0, 0], flip: false };
// Images des yeux (option, sur demande explicite) : fenêtre de pixels bruts de la caméra autour de chaque œil, en gris.
const CROP = { w: 120, h: 60 };
const cropCanvas = document.createElement('canvas');
cropCanvas.width = CROP.w; cropCanvas.height = CROP.h;
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
cropCtx.imageSmoothingEnabled = false;
// Regard en direct
const G = {
  cal: null, vw: 0, vh: 0, filter: null, gaze: null, raw: null, mode: 'point',
  presets: [], preset: 0, zone: -1, zoneSince: 0, lit: new Set(), head: null, dist: 0,
  // Tenue : pose de la tête pendant la calibration, mesures récentes, écart courant, et depuis quand il dépasse le seuil.
  pose0: null, poseBuf: [], pose: null, moved: false, overSince: 0, underSince: 0, sized: true,
  // Mémoire des tenues : une entrée par calibration gardée, et le modèle du moment qui les mélange (voir blendModel).
  mem: [], memKey: '', model: null, blendAt: 0,
};
let blink = new BlinkGate();
window.__regard = { S, C, G, SEQ, REC, summary: () => buildSummary(), exportData: () => buildExport() }; // pour les tests et le dépannage

function show(name) {
  S.screen = name;
  for (const k of ['home', 'preview', 'calib', 'live', 'mesures']) el[k].hidden = k !== name;
  applyTilt(); // de retour sur l'accueil ou l'aperçu : on se remet dans le sens où le téléphone est tenu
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
    // Pose de la tête en 3D et coefficients d'expression : enregistrés pour l'analyse.
    outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true,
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
      const { SimFace } = await import('./sim.js?v=16');
      sim = new SimFace({ seed: 42, vw: innerWidth, vh: innerHeight, camY: -30 });
      window.__regard.sim = sim; // les tests déplacent la tête simulée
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
  if (S.screen === 'calib' && SEQ.stage === 'pursuit') return pursuitPos(now - PURSUIT_LAG); // l'œil suit avec un léger retard
  if (S.screen === 'calib') return [C.vw / 2 || innerWidth / 2, C.vh / 2 || innerHeight / 2];
  // Page retournée : le doigt est repéré sur l'écran physique, les cibles dans la page.
  return S.flip ? [innerWidth - pointer.x, innerHeight - pointer.y] : [pointer.x, pointer.y];
}

function tick(now) {
  requestAnimationFrame(tick);
  let lm = null, W = 480, H = 640, fresh = false, mat = null, bs = null;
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
        // Téléphone tête en bas sans que l'écran ait pivoté : le suivi ne reconnaît pas un visage à l'envers,
        // on lui demande donc de retourner l'image d'abord. Les repères reviennent dans l'image d'origine.
        const r = S.flip ? landmarker.detectForVideo(video, now, { rotationDegrees: 180 }) : landmarker.detectForVideo(video, now);
        lm = (r.faceLandmarks && r.faceLandmarks[0]) || null;
        mat = (r.facialTransformationMatrixes && r.facialTransformationMatrixes[0] && r.facialTransformationMatrixes[0].data) || null;
        bs = (r.faceBlendshapes && r.faceBlendshapes[0] && r.faceBlendshapes[0].categories) || null;
      } catch (e) { onDetectError(e); }
    }
  }
  if (fresh) { S.raw = { lm, mat, bs }; onFrame(lm, W, H, now); }
  if (S.screen === 'live') drawLive(now);
  else if (S.screen === 'calib') sessionTick(now);
}

function onFrame(lm, W, H, now) {
  if (S.lastFrameAt) {
    const inst = 1000 / Math.max(1, now - S.lastFrameAt);
    S.fps = S.fps ? S.fps * 0.9 + inst * 0.1 : inst;
  }
  S.lastFrameAt = now; S.frameW = W; S.frameH = H;
  const m = lm ? extractFeatures(lm, W, H) : null;
  S.m = m;
  if (m) {
    S.lastFaceAt = now; S.eyesOpen = blink.update(m.open, now);
    const dcm = distanceCm(m.irisPx, W, H);
    if (dcm > 0) S.dist = S.dist ? S.dist * 0.9 + dcm * 0.1 : dcm;
  }
  if (S.screen === 'preview') drawPreview(m, W, H, now);
  else if (S.screen === 'calib') {
    const before = C.active ? C.idx : -1;   // cible en cours avant que la calibration n'avance
    recordFrame(m, now, calibStep(m, now), before);
    pursuitStep(m, now);
  }
  else if (S.screen === 'live') liveStep(m, now);
}

// ---------------------------------------------------------------------------
// Aperçu : la caméra en miroir, et un gros plan des yeux pour juger le suivi
// ---------------------------------------------------------------------------
function drawEye(ctx, e, lw) {
  // Tracé dans les coordonnées de l'image caméra ; lw : épaisseur du trait dans ces mêmes unités.
  ctx.lineWidth = lw; ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(255,255,255,.9)';
  ctx.beginPath(); ctx.moveTo(e.a[0], e.a[1]); ctx.lineTo(e.b[0], e.b[1]); ctx.stroke();
  ctx.strokeStyle = COLOR.regard;
  ctx.beginPath(); ctx.arc(e.iris[0], e.iris[1], e.w * 0.2, 0, 6.2832); ctx.stroke();
  ctx.fillStyle = COLOR.regard;
  ctx.beginPath(); ctx.arc(e.iris[0], e.iris[1], lw * 1.1, 0, 6.2832); ctx.fill();
}

/** Place le point (cx, cy) de l'image caméra au centre du canevas, à l'échelle k, tourné de -ang, en miroir. */
function viewTransform(ctx, cw, ch, cx, cy, k, ang) {
  ctx.translate(cw / 2, ch / 2); ctx.scale(-k, k); ctx.rotate(-ang); ctx.translate(-cx, -cy);
}

let viewQuarter = 0; // sens du visage dans l'image, en quarts de tour (0 = droit)
function drawPreview(m, W, H, now) {
  const pv = el.pv, ey = el.eyes;
  // Téléphone tenu de côté ou à l'envers : on redresse l'aperçu pour que le visage reste droit.
  if (m) viewQuarter = Math.round(m.turn / (Math.PI / 2));
  const odd = viewQuarter % 2 !== 0;
  const vw = odd ? H : W, vh = odd ? W : H;           // taille de l'image une fois redressée
  const ph = Math.round(360 * vh / vw);
  if (pv.height !== ph) {
    pv.height = ph;
    pv.style.aspectRatio = `${vw} / ${vh}`;
    pv.style.width = `min(100%, calc(38vh * ${(vw / vh).toFixed(4)}))`;
  }
  const ctx = pv.getContext('2d');
  const cw = pv.width, ch = pv.height, k = cw / vw;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#d6cfbd'; ctx.fillRect(0, 0, cw, ch);
  ctx.save();
  viewTransform(ctx, cw, ch, W / 2, H / 2, k, viewQuarter * Math.PI / 2);
  if (!SIM) ctx.drawImage(video, 0, 0, W, H);
  if (m) for (const e of m.eyes) drawEye(ctx, e, 1.5 / k);
  ctx.restore();

  // Gros plan : bande alignée sur la ligne des yeux, quel que soit leur sens dans l'image.
  const ectx = ey.getContext('2d');
  const ew = ey.width, eh = ey.height;
  ectx.setTransform(1, 0, 0, 1, 0, 0);
  ectx.fillStyle = '#e7e0cf'; ectx.fillRect(0, 0, ew, eh);
  if (m) {
    const r = m.eyes[0].a, l = m.eyes[1].b;            // coins externes : œil droit, œil gauche
    const span = Math.hypot(l[0] - r[0], l[1] - r[1]);
    const ke = ew / (span * 1.45);
    ectx.save();
    viewTransform(ectx, ew, eh, (r[0] + l[0]) / 2, (r[1] + l[1]) / 2, ke, Math.atan2(l[1] - r[1], l[0] - r[0]));
    if (!SIM) ectx.drawImage(video, 0, 0, W, H);
    for (const e of m.eyes) drawEye(ectx, e, 2.5 / ke);
    ectx.restore();
  }

  if (now - S.statusAt > 250) {
    S.statusAt = now;
    const seen = !!m && now - S.lastFaceAt < 500;
    let txt, ok = false;
    if (!seen) {
      txt = cams.length > 1 ? 'Je cherche ton visage… S\'il n\'apparaît pas, change de caméra.' : 'Je cherche ton visage…';
    } else if (m.eyeW < 30) {
      txt = `Rapproche-toi un peu : à environ ${Math.round(S.dist)} cm, tes yeux sont petits dans l'image.`;
    } else if (S.dist < DIST.near) {
      txt = `Un peu trop près, à environ ${Math.round(S.dist)} cm : recule légèrement.`;
    } else {
      ok = true;
      txt = `Visage et iris suivis · à environ ${Math.round(S.dist)} cm · ${Math.round(S.fps)} images/s`;
    }
    el.pvStatus.textContent = txt;
    el.pvStatus.classList.toggle('ok', ok);
    el.btnCalib.disabled = !seen;
    el.btnSeance.disabled = !seen;
  }
}

// ---------------------------------------------------------------------------
// Calibration et séance de mesure
// ---------------------------------------------------------------------------
async function goFullscreen() {
  try {
    const root = document.documentElement;
    if (!document.fullscreenElement && root.requestFullscreen) await root.requestFullscreen({ navigationUI: 'hide' });
  } catch { /* plein écran refusé : on continue dans la fenêtre */ }
}

const centre = () => [C.vw / 2, C.vh / 2];
const moveDot = ([x, y]) => { el.dot.style.transform = `translate(${x}px, ${y}px)`; };

/** Carton d'annonce avant un exercice. Rend false si la séance a été relancée entre-temps. */
async function card(run, step, text, ms) {
  SEQ.stage = 'card';
  el.dot.hidden = true; el.calibInfo.hidden = true;
  el.cardStep.textContent = step; el.cardText.textContent = text; el.calibCard.hidden = false;
  await sleep(ms);
  if (run !== SEQ.run) return false;
  el.calibCard.hidden = true; el.dot.hidden = false; el.calibInfo.hidden = false;
  return true;
}

async function startSession(kind) {
  const run = ++SEQ.run;
  SEQ.kind = kind; SEQ.stage = 'card'; C.active = false;
  hideBanner();
  el.calibFail.hidden = true; el.calibCard.hidden = true; el.calibInfo.hidden = false;
  el.dot.hidden = false; el.dot.classList.remove('go', 'libre');
  el.calibMsg.textContent = kind === 'seance' ? '' : 'Fixe le point'; el.calibCount.textContent = '';
  moveDot([innerWidth / 2, innerHeight / 2]);
  show('calib');
  await goFullscreen();   // appelé dans le geste de l'utilisateur
  await sleep(450);       // le temps que la fenêtre prenne sa taille plein écran
  if (run !== SEQ.run) return;
  C.vw = innerWidth; C.vh = innerHeight;
  // Recalibration courte : le centre et les quatre coins, soit les premières cibles de la liste.
  C.calPts = CALIB_TARGETS.slice(0, kind === 'rapide' ? QUICK_TARGETS : CALIB_TARGETS.length).map(([fx, fy]) => [Math.round(fx * C.vw), Math.round(fy * C.vh)]);
  C.ctrlPts = CONTROL_TARGETS.map(([fx, fy]) => [Math.round(fx * C.vw), Math.round(fy * C.vh)]);
  C.pts = C.calPts; C.into = 'samples'; C.done = afterPoints;
  C.samples = []; C.pursuit = []; C.control = []; C.idx = -1; C.lost = false;
  blink = new BlinkGate();
  recStart(kind);
  if (kind === 'seance' && !(await card(run, '1 SUR 4', 'Fixe chaque point jusqu\'à ce qu\'il parte.', 2800))) return;
  SEQ.stage = 'points'; C.active = true;
  el.calibMsg.textContent = 'Fixe le point';
  nextTarget(performance.now());
}

function armTarget(now) {
  el.dot.classList.remove('go');
  moveDot(C.pts[C.idx]);
  const extra = C.idx === 0 ? T.firstExtra : 0;
  el.dot.style.setProperty('--duree', `${T.settle + extra + T.collect}ms`);
  C.phase = 'move'; C.t0 = now; C.n = 0; C.ring = false; C.extra = extra;
  el.calibCount.textContent = `${C.idx + 1} / ${C.pts.length}`;
  if (C.idx > 0 && !C.lost) el.calibMsg.textContent = '';
}

function nextTarget(now) {
  C.idx++;
  if (C.idx >= C.pts.length) { C.active = false; C.done(); return; }
  armTarget(now);
}

/** Avance un exercice de points fixes (calibration ou contrôle). Rend true si l'image a été retenue. */
function calibStep(m, now) {
  if (!C.active) return false;
  if (!m) {
    if (now - S.lastFaceAt > 800 && !C.lost) { C.lost = true; el.calibMsg.textContent = 'Je ne vois plus tes yeux'; }
    if (C.lost) return false;
  } else if (C.lost) {
    // Le visage est revenu : on reprend la cible en cours depuis le début.
    C.lost = false; el.calibMsg.textContent = 'Fixe le point';
    C[C.into] = C[C.into].filter((s) => s.g !== C.idx);
    armTarget(now);
    return false;
  }
  const t = now - C.t0;
  if (C.phase === 'move') {
    if (t >= T.move && !C.ring) { C.ring = true; void el.dot.offsetWidth; el.dot.classList.add('go'); }
    if (t >= T.move + T.settle + C.extra) { C.phase = 'collect'; C.tc = now; }
    return false;
  }
  let kept = false;
  if (m && S.eyesOpen) {
    const [x, y] = C.pts[C.idx];
    C[C.into].push({ f: m.f, x, y, g: C.idx, dist: S.dist });
    C.n++; kept = true;
  }
  const tc = now - C.tc;
  if ((tc >= T.collect && C.n >= T.minSamples) || tc >= T.collectMax) nextTarget(now);
  return kept;
}

async function afterPoints() {
  const run = SEQ.run;
  if (SEQ.kind === 'rapide') { SEQ.stage = 'idle'; finishCalibration(); return; }
  const seance = SEQ.kind === 'seance';
  // Points ratés (yeux mal vus) : inutile de faire suivre le point mobile, on le dit tout de suite.
  // La séance, elle, continue : elle sert d'abord à enregistrer.
  if (!seance && !calibrate(C.samples).ok) { SEQ.stage = 'idle'; finishCalibration(); return; }
  if (!(await card(run, seance ? '2 SUR 4' : '2 SUR 2', 'Suis le point des yeux, sans bouger la tête.', seance ? 3200 : 2600))) return;
  // Point mobile : il part du centre et parcourt tout l'écran en 20 secondes. Le modèle apprend aussi sur lui :
  // treize points donnent treize positions du regard, le point mobile en donne des centaines.
  [P.cx, P.cy] = centre(); P.ax = 0.42 * C.vw; P.ay = 0.43 * C.vh;
  el.dot.classList.remove('go'); el.dot.classList.add('libre');
  el.calibMsg.textContent = ''; el.calibCount.textContent = 'Suis le point';
  moveDot(centre());
  P.t0 = performance.now() + P.lead;
  SEQ.stage = 'pursuit';
}

/** Position du point de poursuite à l'instant donné (courbe de Lissajous 3:2). */
function pursuitPos(now) {
  const t = clamp(now - P.t0, 0, P.dur) / 1000, w = 2 * Math.PI / (P.dur / 1000);
  return [P.cx + P.ax * Math.sin(3 * w * t), P.cy + P.ay * Math.sin(2 * w * t)];
}

/** Garde l'image pour le modèle pendant le point mobile : la cible est l'endroit où était le point PURSUIT_LAG ms plus tôt. */
function pursuitStep(m, now) {
  if (SEQ.stage !== 'pursuit' || !m || !S.eyesOpen) return;
  // Ni le départ (l'œil accroche le point), ni la toute fin.
  if (now <= P.t0 + 600 || now >= P.t0 + P.dur - 100) return;
  const [x, y] = pursuitPos(now - PURSUIT_LAG);
  C.pursuit.push({ f: m.f, x, y });
}

/**
 * Séance : après le point mobile, le contrôle. Six points fixes à des endroits que la calibration n'a pas montrés.
 * Ils ne servent pas au modèle : ils disent ce qu'il vaut une demi-minute après les points, là où on ne l'a pas réglé.
 */
async function endPursuit() {
  const run = SEQ.run;
  el.dot.classList.remove('libre');
  if (!(await card(run, '3 SUR 4', 'Fixe de nouveau chaque point : c\'est le contrôle.', 3000))) return;
  C.pts = C.ctrlPts; C.into = 'control'; C.done = afterControl; C.idx = -1; C.lost = false;
  SEQ.stage = 'control'; C.active = true;
  el.calibMsg.textContent = 'Fixe le point';
  nextTarget(performance.now());
}

async function afterControl() {
  const run = SEQ.run;
  if (!(await card(run, '4 SUR 4', 'Fixe le point et tourne doucement la tête, comme pour dire non, puis oui.', 4500))) return;
  el.dot.classList.remove('go'); el.dot.classList.add('libre');
  el.calibMsg.textContent = '';
  moveDot(centre());
  el.calibCount.textContent = 'Fixe le point, bouge doucement la tête';
  WG.t0 = performance.now() + 600;
  SEQ.stage = 'wiggle';
}

/** Appelé à chaque rafraîchissement de l'écran pendant une séance. */
function sessionTick(now) {
  if (SEQ.stage === 'pursuit') {
    moveDot(pursuitPos(now));
    if (now - P.t0 >= P.dur) {
      if (SEQ.kind === 'seance') { SEQ.stage = 'card'; endPursuit(); }
      else { SEQ.stage = 'idle'; el.dot.classList.remove('libre'); finishCalibration(); }
    }
  } else if (SEQ.stage === 'wiggle') {
    if (now - WG.t0 >= WG.dur) { SEQ.stage = 'idle'; el.dot.classList.remove('libre'); finishCalibration(); }
  } else if ((SEQ.stage === 'points' || SEQ.stage === 'control') && C.active && S.lastFrameAt && now - S.lastFrameAt > 2500) {
    el.calibMsg.textContent = 'La caméra ne répond plus…';
  }
}

/** Étendue, entre les cibles, de la pose de tête vue par la caméra (médiane par cible). */
function headSpread(samples) {
  const by = new Map();
  for (const s of samples) { if (!by.has(s.g)) by.set(s.g, []); by.get(s.g).push(s.f); }
  if (by.size < 2) return null;
  const deg = 180 / Math.PI;
  const col = (j, k) => {
    const v = [...by.values()].map((rows) => median(rows.map((f) => f[j])) * k);
    return [Math.min(...v), Math.max(...v)];
  };
  // Les mesures sont stockées à l'échelle : ×4 pour les angles et la position, ×8 pour la taille.
  return { yaw: col(8, deg / 4), pitch: col(9, deg / 4), roll: col(10, deg / 4), cx: col(11, 1 / 4), cy: col(12, 1 / 4), sc: col(13, 1 / 8) };
}

function finishCalibration() {
  const seance = SEQ.kind === 'seance', quick = SEQ.kind === 'rapide';
  let res = quick ? calibrateQuick(C.samples) : calibrate(C.samples, { pursuit: C.pursuit });
  // Recalibration courte : pas de cible à mettre de côté pour juger le résultat, donc deux contrôles grossiers.
  // Le modèle appris sur les seuls coins doit retrouver à peu près le centre, et le modèle complet ses propres cibles.
  // Sinon le regard n'a pas suivi les points (ou n'a pas bougé) : mieux vaut recommencer que montrer un point faux.
  const side = Math.min(C.vw, C.vh);
  if (res.ok && quick && (res.check > 0.4 * side || res.fit > 0.25 * side)) res = { ok: false, reason: 'incohérent', nTargets: res.nTargets };
  if (!res.ok) {
    const why = res.reason === 'incohérent' ? 'Je n\'ai pas réussi à suivre ton regard d\'un point à l\'autre.'
      : `Je n'ai bien vu tes yeux que sur ${res.nTargets} points sur ${C.calPts.length}.`;
    if (seance) { openMesures(`${why} La séance est enregistrée quand même.`); return; }
    el.dot.hidden = true; el.calibInfo.hidden = true; el.calibFail.hidden = false;
    el.calibFailMsg.textContent = res.reason === 'incohérent' ? `${why} Fixe bien chaque point jusqu'à ce qu'il parte, et on recommence.`
      : `${why} Plus de lumière sur ton visage, le téléphone un peu plus près, et on recommence.`;
    return;
  }
  if (quick) {
    // Trop peu de cibles pour en mettre de côté : la précision affichée reste celle de la dernière calibration complète.
    const prev = G.cal || {};
    res = { ...res, cvErr: prev.cvErr, cvErrX: prev.cvErrX, cvErrY: prev.cvErrY, perTarget: prev.perTarget || [], alt: prev.alt || {} };
  }
  // Séance : le contrôle juge le modèle qu'on vient d'apprendre, sur des points qu'il n'a pas vus, regardés après.
  if (seance) res.control = controlError(res.model, C.control);
  G.cal = res; G.vw = C.vw; G.vh = C.vh;
  if (!quick) G.head = headSpread(C.samples);
  // Tenue de référence : c'est pour cette position du visage devant la caméra que le repère vaut.
  G.pose0 = poseOf(C.samples.map((q) => q.f)); G.poseBuf = []; G.pose = null; G.moved = false; G.overSince = 0; G.underSince = 0; G.sized = true;
  // Mémoire des tenues : chaque calibration est gardée avec sa tenue. Elle repart de zéro si l'écran ou le sens
  // du téléphone a changé, car les anciennes ne parlent plus du même repère.
  const key = `${C.vw}x${C.vh}:${cameraSide()}`;
  if (G.memKey !== key) { G.mem = []; G.memKey = key; }
  G.mem.push({ stats: res.stats, lambda: res.lambdaYeux, pose: G.pose0, kind: SEQ.kind, nTargets: res.nTargets, at: Date.now() });
  if (G.mem.length > 8) G.mem.shift();
  G.model = null; G.blendAt = 0;
  G.dist = median(C.samples.map((q) => q.dist));
  G.filter = new FixationFilter({ radius: clamp(2.5 * res.jitter, 36, 0.22 * Math.min(C.vw, C.vh)) });
  G.gaze = null; G.raw = null;
  const keep = quick && G.presets.length ? G.preset : -1; // après une recalibration courte, on garde la grille choisie
  setupGrid();
  if (keep >= 0) setPreset(keep);
  renderResult();
  setMode(seance ? 'carte' : quick ? G.mode : 'point');
  if (seance) openMesures(''); else show('live');
  updateBanner();
}

/**
 * Compare, en direct, la pose de la tête aux tenues apprises. Avec plusieurs calibrations en mémoire, le modèle du
 * moment les mélange selon leur ressemblance avec la tenue actuelle ; loin de toutes, le repère ne vaut plus.
 */
function watchPose(m, now) {
  if (!G.pose0 || !m) return;
  G.poseBuf.push([now, m.f]);
  while (G.poseBuf.length && now - G.poseBuf[0][0] > 1200) G.poseBuf.shift();
  if (G.poseBuf.length < 8) return;
  const cur = poseOf(G.poseBuf.map((r) => r[1]));
  // Écart à la tenue apprise la plus proche.
  let c = null;
  for (const e of G.mem) { const k = poseChange(e.pose, cur); if (k && (!c || k.level < c.level)) c = k; }
  if (!c) c = poseChange(G.pose0, cur);
  if (!c) return;
  G.pose = c;
  // Avec une seule calibration, son modèle sert tel quel. À partir de deux, on refait le mélange trois fois par seconde.
  if (G.mem.length > 1 && now - G.blendAt > 300) {
    const b = blendModel(G.mem, cur);
    if (b) { G.model = b.model; G.blendAt = now; }
  }
  if (G.mode === 'carte' && now - (G.statsAt || 0) > 1000) { G.statsAt = now; renderStats(); } // la carte affiche la tenue en direct
  // On signale après 1,5 s au-delà du seuil ; on lève le signal après 1 s revenu nettement en dessous.
  if (c.level >= 1) {
    G.underSince = 0;
    if (!G.overSince) G.overSince = now;
    if (!G.moved && now - G.overSince > 1500) { G.moved = true; updateBanner(); }
  } else {
    G.overSince = 0;
    if (c.level >= 0.8) G.underSince = 0;
    else {
      if (!G.underSince) G.underSince = now;
      if (G.moved && now - G.underSince > 1000) { G.moved = false; updateBanner(); }
    }
  }
}

// ---------------------------------------------------------------------------
// Enregistrement brut d'une séance, pour l'analyse hors ligne
// ---------------------------------------------------------------------------
// Repères gardés : contour des deux yeux, iris, axe du visage, côtés, sourcils et bouche.
const REC_LM = [
  33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
  263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249,
  468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
  10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 18, 200, 199, 175, 152,
  234, 454, 127, 356, 93, 323, 132, 361, 58, 288,
  70, 105, 107, 336, 334, 300, 61, 291, 13, 14,
];
const REC_BS = [
  'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
  'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
  'eyeWideLeft', 'eyeWideRight',
];
const REC_COLUMNS = ['t_ms', 'exercice', 'cible', 'x', 'y', 'retenu', 'yeux_ouverts', 'mesures_x1000', 'reperes_x10000', 'matrice', 'expressions_x1000', 'image_yeux'];
const EYES_FILE = `yeux-${CROP.w}x${CROP.h}-gris.bin`;

function recStart(kind) {
  REC.kind = kind; REC.t0 = performance.now(); REC.startedAt = new Date().toISOString();
  REC.frames = []; REC.bsIdx = null; REC.flip = S.flip; REC.side = cameraSide(); REC.angle = screenAngle();
  // Ce que disait le capteur d'inclinaison au départ : permet de vérifier après coup le sens dans lequel le téléphone était tenu.
  REC.tilt = { by: S.flip ? S.flipBy : '', events: TILT.events, beta: TILT.beta === null ? null : Math.round(TILT.beta), gamma: TILT.gamma === null ? null : Math.round(TILT.gamma), down: TILT.down, manual: TILT.manual };
  REC.withEyes = kind === 'seance' && el.optYeux.checked && !SIM;
  REC.eyes = []; REC.skip = [0, 0, 0, 0];
}

/** Copie, sans rééchantillonnage, les pixels de la caméra autour d'un œil. Rend les gris et le coin de la fenêtre. */
function grabEye(e) {
  const sx = Math.round((e.a[0] + e.b[0]) / 2 - CROP.w / 2), sy = Math.round((e.a[1] + e.b[1]) / 2 - CROP.h / 2);
  cropCtx.clearRect(0, 0, CROP.w, CROP.h);
  cropCtx.drawImage(video, sx, sy, CROP.w, CROP.h, 0, 0, CROP.w, CROP.h);
  const rgba = cropCtx.getImageData(0, 0, CROP.w, CROP.h).data;
  const g = new Uint8Array(CROP.w * CROP.h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  return { g, sx, sy };
}

/** Une ligne par image de la caméra pendant un exercice : 0 = points, 1 = poursuite, 2 = tête, 3 = contrôle. */
function recordFrame(m, now, kept, before) {
  let ex = -1, g = -1, pos = null;
  const fixed = C.into === 'control' ? 3 : 0;   // les points en cours : ceux de la calibration ou ceux du contrôle
  if (kept && before >= 0) { ex = fixed; g = before; pos = C.pts[before]; } // retenue pour la cible qui vient de finir
  else if ((SEQ.stage === 'points' || SEQ.stage === 'control') && C.active && C.idx >= 0) { ex = fixed; g = C.idx; pos = C.pts[C.idx]; }
  else if (SEQ.stage === 'pursuit') { ex = 1; pos = pursuitPos(now); }
  else if (SEQ.stage === 'wiggle' && now >= WG.t0) { ex = 2; pos = centre(); }
  if (ex < 0) return;
  const raw = S.raw || {};
  let L = null, M = null, B = null;
  if (raw.lm) {
    L = new Array(REC_LM.length * 3);
    for (let i = 0; i < REC_LM.length; i++) {
      const q = raw.lm[REC_LM[i]];
      L[3 * i] = Math.round(q.x * 1e4); L[3 * i + 1] = Math.round(q.y * 1e4); L[3 * i + 2] = Math.round(q.z * 1e4);
    }
  }
  if (raw.mat) M = Array.from(raw.mat, (v) => Math.round(v * 1e4) / 1e4);
  if (raw.bs) {
    if (!REC.bsIdx) REC.bsIdx = REC_BS.map((name) => raw.bs.findIndex((c) => c.categoryName === name));
    B = REC.bsIdx.map((i) => (i >= 0 ? Math.round(raw.bs[i].score * 1000) : -1));
  }
  // Images des yeux : toutes les images retenues des points et du contrôle, une sur deux en poursuite, une sur trois pour la tête.
  let Y = null;
  if (REC.withEyes && m) {
    const every = [1, 2, 3, 1][ex];
    if (((ex !== 0 && ex !== 3) || kept) && REC.skip[ex]++ % every === 0) {
      try {
        const r = grabEye(m.eyes[0]), l = grabEye(m.eyes[1]);
        REC.eyes.push(r.g, l.g);
        Y = [REC.eyes.length / 2 - 1, r.sx, r.sy, l.sx, l.sy];
      } catch (e) { console.warn('image des yeux', e); REC.withEyes = false; }
    }
  }
  REC.frames.push([
    Math.round(now - REC.t0), ex, g, Math.round(pos[0] * 10) / 10, Math.round(pos[1] * 10) / 10,
    kept ? 1 : 0, m && S.eyesOpen ? 1 : 0,
    m ? Array.from(m.f.subarray(0, N_DIRECT), (v) => Math.round(v * 1000)) : null, L, M, B, Y,
  ]);
}

function recCounts() {
  const n = [0, 0, 0, 0];
  for (const f of REC.frames) n[f[1]]++;
  return n;
}

function buildExport() {
  const track = stream && stream.getVideoTracks()[0];
  const set = track ? track.getSettings() : {};
  const c = G.cal;
  return {
    format: 'regard-mesures', version: 4, date: REC.startedAt, kind: REC.kind,
    meta: {
      pageVersion: VERSION, userAgent: navigator.userAgent, vw: C.vw, vh: C.vh, dpr: window.devicePixelRatio,
      screen: [screen.width, screen.height], orientation: (screen.orientation && screen.orientation.type) || '',
      frame: [S.frameW, S.frameH], fps: Math.round(S.fps * 10) / 10, delegate: S.delegate,
      camera: { label: track ? track.label : '', width: set.width, height: set.height, frameRate: set.frameRate, facingMode: set.facingMode },
      cameras: cams.map((d) => d.label), cameraIndex: camIndex, cmPerPxAssumed: CM_PER_PX, distanceCm: Math.round(G.dist * 10) / 10,
      // Téléphone tenu tête en bas : l'image est analysée après un demi-tour (les repères restent dans l'image d'origine)
      // et la page est affichée après un demi-tour : x et y sont ceux de la personne, la caméra est du côté des grands y.
      flipped: REC.flip, pageRotated: REC.flip, cameraSide: REC.side || (REC.flip ? 'bas' : 'haut'), screenAngle: REC.angle || 0,
      // Capteur d'inclinaison au début de l'enregistrement : by = qui a retourné la page ('capteur', 'lien' ou ''),
      // beta/gamma en degrés (beta < 0 : haut du téléphone vers le bas), down = tête en bas d'après le capteur.
      tilt: REC.tilt || null,
    },
    eyeImages: REC.eyes.length ? {
      file: EYES_FILE, width: CROP.w, height: CROP.h, count: REC.eyes.length / 2,
      layout: 'par image : œil droit puis œil gauche, un octet de gris par pixel, ligne par ligne ; colonne image_yeux = [numéro, x et y du coin de la fenêtre droite, puis gauche, en pixels caméra]',
    } : null,
    timings: T, targets: C.calPts, controlTargets: C.ctrlPts,
    pursuit: { t0_ms: Math.round(P.t0 - REC.t0), ...{ lead: P.lead, dur: P.dur, cx: P.cx, cy: P.cy, ax: P.ax, ay: P.ay }, formula: 'x = cx + ax*sin(3wt), y = cy + ay*sin(2wt), w = 2*pi/dur' },
    wiggle: { t0_ms: Math.round(WG.t0 - REC.t0), dur: WG.dur },
    calibration: c ? { set: c.setName, lambda: c.lambda, cvErrPx: c.cvErr, cvErrXPx: c.cvErrX, cvErrYPx: c.cvErrY, jitterPx: c.jitter, alt: c.alt, perTarget: c.perTarget, nSamples: c.nSamples, nTargets: c.nTargets, head: G.head , quick: !!c.quick, checkPx: c.check ?? null, fitPx: c.fit ?? null, pose: G.pose0,
      // Point mobile : nombre d'images, s'il a servi au modèle, et l'erreur du meilleur modèle sans lui et avec lui.
      pursuit: c.pursuit || null, pursuitLagMs: PURSUIT_LAG,
      // Contrôle (séance) : points jamais vus, regardés après le point mobile. Erreur, décalage moyen, erreur une fois le décalage ôté.
      control: c.control ? { n: c.control.n, errPx: c.control.err, offsetPx: c.control.offset, spreadPx: c.control.spread, perTarget: c.control.per.map((t) => [t.g, t.x, t.y, Math.round(t.px), Math.round(t.py), Math.round(t.err)]) } : null,
      memory: G.mem.map((e) => ({ kind: e.kind, nTargets: e.nTargets, lambda: e.lambda, pose: e.pose, at: new Date(e.at).toISOString() })) } : null,
    columns: REC_COLUMNS, landmarkIndex: REC_LM, blendshapeNames: REC_BS,
    frames: REC.frames,
  };
}

function buildSummary() {
  const c = G.cal, px = (v) => `${Math.round(v)} px`, rg = (r, d = 1) => `${r[0].toFixed(d)}…${r[1].toFixed(d)}`;
  const n = recCounts();
  const t = REC.tilt || {};
  const sens = REC.flip ? ` · téléphone tête en bas (caméra en bas, ${t.by === 'capteur' ? 'détecté' : 'choisi'})`
    : REC.angle && REC.angle !== 180 ? ` · téléphone sur le côté (caméra à ${REC.side})`
    : t.down ? ' · ATTENTION : téléphone tête en bas d\'après le capteur, page non retournée' : '';
  const out = [
    `Regard · résumé des mesures · v2 · page v${VERSION}`,
    `écran ${C.vw}×${C.vh} px CSS · dpr ${window.devicePixelRatio} · caméra ${S.frameW}×${S.frameH} · ${Math.round(S.fps)} img/s · ${S.delegate}${sens}`,
    `images : points ${n[0]} · poursuite ${n[1]} · contrôle ${n[3]} · tête ${n[2]}`,
  ];
  if (c && c.quick) out.push(`recalibration courte sur ${c.nTargets} points · λ ${c.lambda} · contrôle au centre ${px(c.check)} · tremblement ${px(c.jitter)} · distance ≈ ${Math.round(G.dist)} cm · précision non mesurée${c.cvErr ? ` (dernière calibration complète : ${px(c.cvErr)})` : ''}`);
  else if (c) {
    const alts = Object.entries(c.alt).map(([name, v]) => `${name} ${px(v)}`).join(' · ');
    const pu = c.pursuit;
    if (pu) out.push(`point mobile : ${pu.n} images · ${pu.used ? 'utilisé pour la forme du modèle' : pu.cvWith === null ? 'trop peu pour servir' : 'écarté'} · cible jamais vue : sans lui ${px(pu.cvWithout)}${pu.cvWith === null ? '' : `, avec lui ${px(pu.cvWith)}`}${pu.offset ? ` · regard vu par le modèle, par rapport au point mobile : dx ${Math.round(pu.offset[0])} dy ${Math.round(pu.offset[1])}` : ''}`);
    out.push(`validation croisée${pu && pu.used ? ' (avec le point mobile)' : ''} : ${alts} → « ${c.setName} », λ ${c.lambda} · largeur ${px(c.cvErrX)} · hauteur ${px(c.cvErrY)} · tremblement ${px(c.jitter)} · distance ≈ ${Math.round(G.dist)} cm`);
    const k = c.control;
    if (k) out.push(`contrôle (${k.n} points jamais vus, après le point mobile) : erreur ${px(k.err)} · décalage dx ${Math.round(k.offset[0])} dy ${Math.round(k.offset[1])} · une fois le décalage ôté ${px(k.spread)} · par point : ${k.per.map((t) => Math.round(t.err)).join(' ')}`);
    else if (REC.kind === 'seance') out.push('contrôle : trop peu de points exploitables');
  }
  const h = G.head;
  if (h) out.push(`tête, médianes par cible : lacet ${rg(h.yaw)}° · tangage ${rg(h.pitch)}° · roulis ${rg(h.roll)}° · cx ${rg(h.cx, 3)} · cy ${rg(h.cy, 3)} · taille ${rg(h.sc, 3)}`);
  out.push('cible x y | écart hors apprentissage dx dy | médianes des 14 mesures ×1000');
  const by = new Map();
  for (const s of C.samples) { if (!by.has(s.g)) by.set(s.g, []); by.get(s.g).push(s.f); }
  for (const [g, rows] of [...by.entries()].sort((a, b) => a[0] - b[0])) {
    const t = c && !c.quick && c.perTarget.find((q) => q.g === g); // après une recalibration courte, les écarts gardés datent d'avant
    const med = Array.from({ length: N_DIRECT }, (_, j) => Math.round(median(rows.map((f) => f[j])) * 1000));
    out.push(`${g} ${C.calPts[g][0]} ${C.calPts[g][1]} | ${t ? `${Math.round(t.px - t.x)} ${Math.round(t.py - t.y)}` : '- -'} | ${med.join(' ')}`);
  }
  return out.join('\n');
}

// --- Fichier zip (une seule entrée), sans bibliothèque ---
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(bytes) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
async function deflateRaw(data) {
  if (typeof CompressionStream !== 'function') return null;
  try {
    const out = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(out).arrayBuffer());
  } catch { return null; }
}
/** @param entries [{ name, data: Uint8Array }] */
async function makeZip(entries) {
  const d = new Date();
  const dosTime = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const dosDate = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  const parts = [], central = [];
  let offset = 0;
  for (const e of entries) {
    const nameBytes = new TextEncoder().encode(e.name);
    const crc = crc32(e.data);
    const packed = await deflateRaw(e.data);
    const body = packed || e.data, method = packed ? 8 : 0;
    const head = (sig, size, isCentral) => {
      const v = new DataView(new ArrayBuffer(size));
      v.setUint32(0, sig, true);
      let o = 4;
      if (isCentral) { v.setUint16(o, 20, true); o += 2; }   // version d'origine (répertoire central seulement)
      v.setUint16(o, 20, true); v.setUint16(o + 2, 0x0800, true); v.setUint16(o + 4, method, true);
      v.setUint16(o + 6, dosTime, true); v.setUint16(o + 8, dosDate, true);
      v.setUint32(o + 10, crc, true); v.setUint32(o + 14, body.length, true); v.setUint32(o + 18, e.data.length, true);
      v.setUint16(o + 22, nameBytes.length, true);
      if (isCentral) v.setUint32(42, offset, true);         // position de l'entrée dans le fichier
      return v;
    };
    parts.push(head(0x04034b50, 30, false), nameBytes, body);
    central.push(head(0x02014b50, 46, true), nameBytes);
    offset += 30 + nameBytes.length + body.length;
  }
  const centralSize = central.reduce((a, p) => a + (p.byteLength || p.length), 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, entries.length, true); end.setUint16(10, entries.length, true);
  end.setUint32(12, centralSize, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: 'application/zip' });
}

function openMesures(note) {
  const n = recCounts();
  const parts = [];
  if (n[0]) parts.push(`${n[0]} pour les points`);
  if (n[1]) parts.push(`${n[1]} pour la poursuite`);
  if (n[3]) parts.push(`${n[3]} pour le contrôle`);
  if (n[2]) parts.push(`${n[2]} pour la tête`);
  const base = REC.frames.length
    ? `${REC.frames.length} images enregistrées : ${parts.join(', ')}.`
    : 'Rien d\'enregistré pour l\'instant : lance une calibration ou une séance.';
  const nEyes = REC.eyes.length / 2;
  el.mesInfo.textContent = (note ? `${note} ${base}` : base) + (nEyes ? ` ${nEyes} d'entre elles ont leurs deux images des yeux.` : '');
  el.mesFine.textContent = nEyes
    ? `Le fichier contient des nombres (la position des repères de tes yeux et de ton visage) et ${nEyes * 2} petites images en gris de tes yeux, de ${CROP.w} × ${CROP.h} pixels. Rien n'est envoyé par la page : c'est toi qui choisis à qui tu donnes le fichier.`
    : 'Le fichier ne contient que des nombres : la position des repères de tes yeux et de ton visage, image par image. Aucune image, et rien n\'est envoyé par la page.';
  el.btnZip.disabled = !REC.frames.length; el.btnCopy.disabled = !REC.frames.length;
  el.btnMesBack.textContent = G.cal ? 'Voir le résultat' : 'Revenir à l\'aperçu';
  el.mesMsg.textContent = ''; el.mesMsg.classList.remove('err'); el.mesText.hidden = true;
  show('mesures');
}

// ---------------------------------------------------------------------------
// En direct
// ---------------------------------------------------------------------------
function liveStep(m, now) {
  if (G.cal) watchPose(m, now);
  if (!G.cal || !m || !S.eyesOpen) return; // clignement ou visage perdu : le point reste où il était
  const p = predict(G.model || G.cal.model, m.f);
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
  const s = suggestGrid(G.cal.cvErrX, G.cal.cvErrY, G.vw, h);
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
  const c = G.cal;
  el.errMain.textContent = `Précision estimée ≈ ${fr(c.cvErr * CM_PER_PX)} cm`;
  let sub = `≈ ${fr(c.cvErrX * CM_PER_PX)} cm en largeur · ${fr(c.cvErrY * CM_PER_PX)} cm en hauteur`;
  if (G.dist) sub += ` · à environ ${Math.round(G.dist)} cm`;
  sub += c.quick ? '. Recalibré sur 5 points : cette marge est celle de la dernière calibration complète.' : '. Le halo rouge montre cette marge.';
  el.errSub.textContent = sub;
}

/** Décalage [dx, dy] en mots : de combien, et vers où, le point calculé tombe à côté. */
function offsetWords([dx, dy]) {
  const parts = [];
  if (Math.abs(dy) >= 5) parts.push(`${Math.round(Math.abs(dy))} px trop ${dy > 0 ? 'bas' : 'haut'}`);
  if (Math.abs(dx) >= 5) parts.push(`${Math.round(Math.abs(dx))} px trop à ${dx > 0 ? 'droite' : 'gauche'}`);
  return parts.length ? `en moyenne ${parts.join(', ')}` : 'sans décalage net';
}

function renderStats() {
  const c = G.cal;
  const lines = [
    `≈ ${fr(c.cvErr * CM_PER_PX)} cm (largeur ${fr(c.cvErrX * CM_PER_PX)} · hauteur ${fr(c.cvErrY * CM_PER_PX)}) · ${Math.round(c.cvErr)} px · à environ ${Math.round(G.dist)} cm`,
  ];
  // Le contrôle : ce que vaut le modèle sur des points qu'il n'a pas vus, une demi-minute après les points fixes.
  // C'est le chiffre le plus honnête des deux : il voit ce qui a bougé entre-temps (yeux, tenue).
  const k = c.control;
  if (k) lines.push(`contrôle sur ${k.n} points jamais vus : ≈ ${fr(k.err * CM_PER_PX)} cm (${Math.round(k.err)} px) · ${offsetWords(k.offset)}`);
  // Ce que le point mobile a changé, sur la même épreuve : une cible fixe que le modèle n'a pas vue.
  const pu = c.pursuit;
  if (pu && pu.used) lines.push(`point mobile : ${pu.n} images · sans lui ≈ ${fr(pu.cvWithout * CM_PER_PX)} cm (${Math.round(pu.cvWithout)} px)`);
  else if (pu && pu.cvWith !== null) lines.push(`point mobile : ${pu.n} images, écartées (avec lui ≈ ${Math.round(pu.cvWith)} px) : le regard ne l'a pas assez suivi`);
  else if (pu) lines.push(`point mobile : ${pu.n} images, trop peu pour servir`);
  lines.push(`tremblement ≈ ${fr(c.jitter * CM_PER_PX)} cm · modèle « ${c.setName} » · ${c.nSamples} images · ${Math.round(S.fps)} images/s · ${S.delegate} · ${S.frameW}×${S.frameH}`);
  if (G.head) {
    const half = (r) => fr((r[1] - r[0]) / 2);
    lines.push(`tête : lacet ±${half(G.head.yaw)}° · tangage ±${half(G.head.pitch)}° · modèle avec tête ≈ ${fr(c.alt['yeux+tête'] * CM_PER_PX)} cm`);
  }
  if (c.quick) lines.push('Recalibré depuis sur 5 points : carte et précision de la dernière calibration complète.');
  if (G.pose) {
    const pct = Math.round(G.pose.dist * 100);
    lines.push(`${G.mem.length > 1 ? `${G.mem.length} tenues apprises · écart à la plus proche` : 'écart à la tenue apprise'} : tête tournée de ${fr(G.pose.rot)}° · déplacée de ${fr(G.pose.shift)} cm · distance ${pct > 0 ? '+' : pct < 0 ? '−' : ''}${Math.abs(pct)} %`);
  }
  el.stats.replaceChildren(...lines.map((t) => {
    const d = document.createElement('div'); d.textContent = t; return d;
  }));
  $('btnForget').hidden = G.mem.length < 2;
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
    ctx.globalAlpha = lost || G.moved ? 0.35 : 1;
    if (G.mode === 'point') {
      // Halo d'incertitude : une ellipse, car la largeur est mieux connue que la hauteur.
      const rx = clamp(1.5 * G.cal.cvErrX, 14, 0.3 * w), ry = clamp(1.5 * G.cal.cvErrY, 14, 0.3 * h);
      ctx.fillStyle = 'rgba(217,72,43,.16)';
      ctx.beginPath(); ctx.ellipse(x, y, rx, ry, 0, 0, 6.2832); ctx.fill();
      ctx.strokeStyle = COLOR.regard; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.ellipse(x, y, rx, ry, 0, 0, 6.2832); ctx.stroke();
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
  // Points du contrôle (séance), en pointillé : du point (carré) à l'endroit où le modèle l'a placé, une demi-minute après.
  const k = G.cal.control;
  if (!k) return;
  ctx.strokeStyle = COLOR.encre; ctx.lineWidth = 1.5;
  for (const t of k.per) {
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(t.x, t.y); ctx.lineTo(t.px, t.py); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(t.px, t.py, 4, 0, 6.2832); ctx.stroke();
    ctx.strokeRect(t.x - 5, t.y - 5, 10, 10);
  }
}

// ---------------------------------------------------------------------------
// Le repère appris ne vaut que pour la fenêtre calibrée, et pour la tenue de la calibration
// ---------------------------------------------------------------------------
function showBanner(msg) { el.bannerMsg.textContent = msg; el.banner.hidden = false; }
function hideBanner() { el.banner.hidden = true; }
/** Un seul bandeau, deux raisons : l'écran a changé de taille, ou la personne a changé de position (voir watchPose). */
function updateBanner() {
  if (!G.cal) { hideBanner(); return; }
  if (!G.sized) showBanner('L\'écran a changé de taille : le repère n\'est plus bon.');
  else if (G.moved) showBanner('Position nouvelle : le point est moins fiable. Recalibre pour que je l\'apprenne, ou reprends ta place.');
  else hideBanner();
}

let resizeTimer = 0;
addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    const changed = (vw, vh) => Math.abs(innerWidth - vw) > 0.03 * vw || Math.abs(innerHeight - vh) > 0.03 * vh;
    if (S.screen === 'calib' && SEQ.stage !== 'idle' && SEQ.stage !== 'card' && changed(C.vw, C.vh)) startSession(SEQ.kind);
    else if (S.screen === 'live' && G.cal) { G.sized = !changed(G.vw, G.vh); updateBanner(); }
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
  if (document.visibilityState === 'visible') checkVersion();
});
addEventListener('pagehide', stopCamera);

// ---------------------------------------------------------------------------
// Version : la page affiche la sienne et se recharge quand une plus récente est en ligne
// ---------------------------------------------------------------------------
// Un onglet resté ouvert, ou rouvert par le navigateur depuis sa réserve, fait tourner l'ancienne page sans le dire.
// Le même coin dit aussi ce que voit le capteur d'inclinaison (« à l'endroit » ou « tête en bas ») : sur une capture
// d'écran, on sait tout de suite quelle version tourne et si le téléphone donne son sens.
let newerVersion = 0;
function showVersion() {
  const sens = TILT.side ? ` · sur le côté, caméra à ${TILT.side}` : TILT.down === null ? '' : TILT.down ? ' · tête en bas' : ' · à l\'endroit';
  const text = newerVersion ? `v${VERSION} · v${newerVersion} en ligne : recharge la page` : `v${VERSION}${sens}`;
  for (const s of document.querySelectorAll('.screen')) { s.dataset.ver = text; s.classList.toggle('perimee', !!newerVersion); }
}
let versionBusy = false, versionAgain = false;
async function checkVersion() {
  // Une vérification déjà en route a pu partir avant une mise en ligne : on en refait une derrière elle.
  if (versionBusy) { versionAgain = true; return; }
  versionBusy = true;
  try {
    const r = await fetch(`./version.json?t=${Date.now()}`, { cache: 'no-store' });
    const v = r.ok ? Number((await r.json()).version) : 0;
    if (v > VERSION) {
      newerVersion = v;
      showVersion();
      // Jamais pendant une calibration, une séance ou un résultat : on ne fait rien perdre.
      if (S.screen === 'home' || S.screen === 'preview') {
        let tried = '';
        try { tried = sessionStorage.getItem('regard-maj') || ''; sessionStorage.setItem('regard-maj', String(v)); } catch { tried = String(v); }
        // Une seule tentative par version : si elle n'a pas suffi, le coin de l'écran le dit et on n'insiste pas.
        if (tried !== String(v)) {
          const u = new URL(location.href);
          u.searchParams.set('v', String(v));
          location.replace(u.href);
        }
      }
    }
  } catch { /* hors ligne, ou fichier absent : on continue avec la version chargée */ }
  versionBusy = false;
  if (versionAgain) { versionAgain = false; checkVersion(); }
}
showVersion();
checkVersion();

// ---------------------------------------------------------------------------
// Boutons
// ---------------------------------------------------------------------------
function homeMsg(text, isErr = false) {
  el.homeMsg.textContent = text;
  el.homeMsg.classList.toggle('err', isErr);
}

el.btnStart.addEventListener('click', async () => {
  el.btnStart.disabled = true;
  checkVersion();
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

// ---------------------------------------------------------------------------
// Téléphone tenu tête en bas (caméra sous l'écran)
// ---------------------------------------------------------------------------
// Quand l'écran ne pivote pas, la caméra voit le visage à l'envers et le suivi, qui ne connaît que les visages
// à l'endroit, se pose n'importe où (sur la bouche, par exemple). On analyse alors l'image après un demi-tour,
// et la page fait un demi-tour elle aussi : pour la personne, tout reste à l'endroit.
async function setFlip(on, by) {
  if (flipBusy || on === S.flip) return;
  flipBusy = true;
  const b = $('btnFlip');
  b.disabled = true;
  S.flip = on; S.flipBy = by;
  blink = new BlinkGate(); S.dist = 0;
  b.setAttribute('aria-pressed', String(on));
  b.textContent = on ? 'Page retournée ✓ · caméra en bas · toucher pour annuler' : 'Téléphone tenu tête en bas ? Retourner la page';
  document.body.classList.toggle('tete-en-bas', on);
  viewQuarter = on ? 2 : 0; // sens attendu du visage dans l'image, en attendant que le suivi le retrouve
  // Le suivi garde en mémoire le visage qu'il croyait voir : on le relance pour qu'il reparte de zéro.
  if (landmarker && !SIM) {
    const old = landmarker; landmarker = null;
    try { old.close(); } catch { /* déjà fermé */ }
    try { await makeLandmarker(S.delegate === 'CPU' ? 'CPU' : 'GPU'); } catch (e) { el.pvStatus.textContent = explain(e); }
  }
  b.disabled = false;
  flipBusy = false;
  b.hidden = screenAngle() !== 0 && !on;
}
// Le lien : choix de la personne. Il prend le pas sur le capteur jusqu'au prochain chargement de la page.
$('btnFlip').addEventListener('click', () => { TILT.manual = true; setFlip(!S.flip, 'lien'); });

// Le capteur d'inclinaison du téléphone dit dans quel sens il est tenu : la page se retourne alors toute seule.
// beta (norme W3C) : 0 à plat, +90 debout haut de l'écran vers le haut, −90 debout haut de l'écran vers le bas.
function onTilt(e) {
  if (typeof e.beta !== 'number' || typeof e.gamma !== 'number') return;
  TILT.events++; TILT.beta = e.beta; TILT.gamma = e.gamma;
  const b = e.beta * Math.PI / 180, g = e.gamma * Math.PI / 180;
  // Le « haut » (opposé de la pesanteur) vu dans le plan de l'écran : uy vers le haut du téléphone, ux vers sa droite.
  const uy = Math.sin(b), ux = -Math.cos(b) * Math.sin(g);
  // On ne tranche que téléphone redressé d'au moins 20° et tenu en hauteur (pas couché sur le côté) ; à plat, on ne change rien.
  const down = Math.abs(uy) > 0.34 && Math.abs(uy) > Math.abs(ux) ? uy < 0 : null;
  // Tenu sur le côté : si le haut physique est vers la gauche du téléphone, son bord droit est en bas, donc son bord
  // du haut (celui de la caméra) est passé à la droite de la personne.
  const side = Math.abs(ux) > 0.34 && Math.abs(ux) > Math.abs(uy) ? (ux < 0 ? 'droite' : 'gauche') : '';
  if (side !== TILT.side) { TILT.side = side; showVersion(); }
  if (down === TILT.cand) return;
  TILT.cand = down;
  clearTimeout(TILT.timer);
  if (down === null) return;
  // Le sens doit tenir un instant (pas de bascule pendant le geste). Une minuterie, et non l'événement suivant :
  // un téléphone parfaitement immobile n'envoie plus d'événements.
  TILT.timer = setTimeout(() => { TILT.down = down; showVersion(); applyTilt(); }, 700);
}
/** Angle dont le système a tourné l'écran par rapport au sens naturel du téléphone (0 : il ne l'a pas tourné). */
function screenAngle() { return (screen.orientation && screen.orientation.angle) || 0; }
function applyTilt() {
  // Le lien « tête en bas » n'a de sens que si le système n'a pas tourné l'écran lui-même.
  $('btnFlip').hidden = screenAngle() !== 0 && !S.flip;
  if (TILT.manual) return;
  let want;
  if (screenAngle() !== 0) {
    // Le système a lui-même tourné la page (paysage, ou demi-tour sur une tablette) : l'image de la caméra arrive
    // déjà dans le bon sens. Il ne faut surtout pas la retourner, même en plein résultat.
    if (!S.flip) return;
    want = false;
  } else {
    if (TILT.down === null) return;
    if (S.screen !== 'home' && S.screen !== 'preview') return; // jamais pendant une calibration, une séance ou un résultat
    want = TILT.down;
  }
  if (flipBusy) { setTimeout(applyTilt, 300); return; }
  if (want !== S.flip) setFlip(want, 'capteur');
}
addEventListener('deviceorientation', onTilt);
if (screen.orientation && screen.orientation.addEventListener) screen.orientation.addEventListener('change', applyTilt);
addEventListener('resize', applyTilt);
/** De quel côté de l'écran se trouve la caméra, vue par la personne (le bord du haut du téléphone). */
function cameraSide() {
  const angle = screenAngle();
  if (angle === 0) return S.flip ? 'bas' : 'haut';
  if (angle === 180) return 'bas';
  // En paysage, le capteur dit où est passé le haut du téléphone ; à défaut, la convention habituelle des téléphones.
  return TILT.side || (angle === 90 ? 'gauche' : 'droite');
}
el.btnCalib.addEventListener('click', () => startSession('calib'));
el.btnSeance.addEventListener('click', () => startSession('seance'));
el.btnRetry.addEventListener('click', () => startSession(SEQ.kind === 'rapide' && G.cal ? 'rapide' : 'calib'));
// En direct, recalibrer veut dire « j'ai bougé » : cinq points suffisent. La calibration complète (points, puis point
// mobile) reste dans la carte de précision.
el.btnRecal.addEventListener('click', () => startSession(G.cal ? 'rapide' : 'calib'));
el.bannerBtn.addEventListener('click', () => startSession(G.cal ? 'rapide' : 'calib'));
$('btnFull').addEventListener('click', () => startSession('calib'));
// Si une calibration a mal tourné, elle fausse le mélange : ce bouton ne garde que la dernière.
$('btnForget').addEventListener('click', () => { G.mem = G.mem.slice(-1); G.model = null; G.blendAt = 0; renderStats(); });
el.btnBack.addEventListener('click', () => show('preview'));

// Mesures : fichier complet ou résumé à coller
el.btnMesures.addEventListener('click', () => openMesures(''));
el.btnMesSeance.addEventListener('click', () => startSession('seance'));
el.btnMesBack.addEventListener('click', () => show(G.cal ? 'live' : 'preview'));

function mesMsg(text, isErr = false) {
  el.mesMsg.textContent = text;
  el.mesMsg.classList.toggle('err', isErr);
}

el.btnZip.addEventListener('click', async () => {
  el.btnZip.disabled = true;
  try {
    const d = new Date(REC.startedAt), p2 = (v) => String(v).padStart(2, '0');
    const stamp = `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}`; // heure locale
    const name = `regard-mesures-${stamp}`;
    const entries = [{ name: `${name}.json`, data: new TextEncoder().encode(JSON.stringify(buildExport())) }];
    if (REC.eyes.length) {
      const all = new Uint8Array(REC.eyes.length * CROP.w * CROP.h);
      REC.eyes.forEach((g, i) => all.set(g, i * CROP.w * CROP.h));
      entries.push({ name: EYES_FILE, data: all });
    }
    const blob = await makeZip(entries);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = `${name}.zip`;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    const size = blob.size > 1.5e6 ? `${fr(blob.size / 1e6)} Mo` : `${Math.round(blob.size / 1024)} Ko`;
    mesMsg(`Fichier ${name}.zip enregistré (${size}). Joins-le à ta conversation avec Claude.`);
  } catch (e) {
    console.error(e);
    mesMsg(`Le fichier n'a pas pu être créé (${String(e.message || e).slice(0, 80)}). Essaie le résumé.`, true);
  }
  el.btnZip.disabled = false;
});

el.btnCopy.addEventListener('click', async () => {
  const text = buildSummary();
  try {
    await navigator.clipboard.writeText(text);
    mesMsg('Résumé copié : colle-le dans ta conversation avec Claude.');
  } catch {
    // Presse-papiers refusé : on montre le texte, déjà sélectionné, à copier à la main.
    el.mesText.value = text; el.mesText.hidden = false;
    el.mesText.focus(); el.mesText.select();
    mesMsg('Copie le texte ci-dessous, puis colle-le dans ta conversation avec Claude.');
  }
});
for (const b of el.bar.querySelectorAll('[data-mode]')) b.addEventListener('click', () => setMode(b.dataset.mode));
$('gridLess').addEventListener('click', () => setPreset(G.preset - 1));
$('gridMore').addEventListener('click', () => setPreset(G.preset + 1));
el.stage.addEventListener('pointerdown', () => {
  if (G.mode === 'zones' && G.lit.size) { G.lit.clear(); G.zone = -1; updateZonesSub(); }
});

// Le suivi se charge en arrière-plan dès l'ouverture, pour être prêt au premier clic.
loadTracker().catch(() => {});
requestAnimationFrame(tick);
