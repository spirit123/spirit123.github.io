// Tests du calcul sur un visage simulé. Lancer : node tests/core.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  LM, extractFeatures, calibrate, calibrateQuick, predict, fitRidge, FixationFilter, pickZone, BlinkGate,
  CALIB_TARGETS, QUICK_TARGETS, suggestGrid, median, distanceCm, poseOf, poseChange, POSE_LIMITS,
  ridgeStats, fitRidgeBlend, blendModel, poseWeight,
  withProducts, N_DIRECT, FEATURE_SETS, PURSUIT_LAG, PURSUIT_MIN, shapeStats, CONTROL_TARGETS, controlError,
} from '../regard/gaze-core.js';
import { SimFace } from '../regard/sim.js';

const IMG_W = 480, IMG_H = 640;
let failures = 0;
function check(name, fn) {
  try { fn(); console.log('  ok   ' + name); }
  catch (e) { failures++; console.log('  FAIL ' + name + '\n       ' + e.message); }
}

function runCalibration(sim, { settle = 8, frames = 27 } = {}) {
  const samples = [];
  CALIB_TARGETS.forEach(([fx, fy], g) => {
    const x = fx * sim.vw, y = fy * sim.vh;
    for (let i = 0; i < settle; i++) sim.frame(x, y);
    for (let i = 0; i < frames; i++) {
      const m = extractFeatures(sim.frame(x, y), IMG_W, IMG_H);
      if (m) samples.push({ f: m.f, x, y, g });
    }
  });
  return samples;
}

function testError(sim, model, n = 250, framesPer = 6) {
  // Erreur sur des points tirés au hasard dans l'écran, médiane de quelques images par point.
  const errs = [];
  const rnd = sim.rand;
  for (let i = 0; i < n; i++) {
    const x = (0.06 + 0.88 * rnd()) * sim.vw, y = (0.05 + 0.9 * rnd()) * sim.vh;
    for (let j = 0; j < 6; j++) sim.frame(x, y);
    const px = [], py = [];
    for (let j = 0; j < framesPer; j++) {
      const m = extractFeatures(sim.frame(x, y), IMG_W, IMG_H);
      const p = predict(model, m.f); px.push(p[0]); py.push(p[1]);
    }
    errs.push(Math.hypot(median(px) - x, median(py) - y));
  }
  return { mean: errs.reduce((a, b) => a + b, 0) / n, med: median(errs) };
}

const cm = (px, sim) => (px * sim.cmPerPx).toFixed(2) + ' cm';

console.log('\n== Briques de base ==');
check('fitRidge retrouve une relation linéaire connue', () => {
  const s = [];
  let seed = 7; const r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 200; i++) {
    const f = Float64Array.from({ length: 14 }, () => r() * 2 - 1);
    s.push({ f, x: 300 + 40 * f[0] - 25 * f[2] + 5 * f[5], y: 500 + 60 * f[2] + 10 * f[1], g: i % 13 });
  }
  const m = fitRidge(s, [0, 1, 2, 3, 4, 5, 6, 7], 1e-9);
  const p = predict(m, s[3].f);
  assert.ok(Math.abs(p[0] - s[3].x) < 1e-3 && Math.abs(p[1] - s[3].y) < 1e-3);
});
check('extractFeatures refuse un visage incomplet', () => {
  assert.equal(extractFeatures(null, IMG_W, IMG_H), null);
  assert.equal(extractFeatures(new Array(468).fill({ x: 0.5, y: 0.5, z: 0 }), IMG_W, IMG_H), null);
});
check('regard vers la droite de l\'écran et vers le bas : les mesures bougent dans le bon sens', () => {
  const sim = new SimFace({ seed: 3, noise: 0, fixNoise: 0, sway: { pos: 0, ang: 0 } });
  const a = extractFeatures(sim.frame(0.1 * sim.vw, 0.5 * sim.vh), IMG_W, IMG_H).f;
  const b = extractFeatures(sim.frame(0.9 * sim.vw, 0.5 * sim.vh), IMG_W, IMG_H).f;
  const c = extractFeatures(sim.frame(0.5 * sim.vw, 0.1 * sim.vh), IMG_W, IMG_H).f;
  const d = extractFeatures(sim.frame(0.5 * sim.vw, 0.9 * sim.vh), IMG_W, IMG_H).f;
  // L'écran vu par la personne est en miroir de l'image caméra : droite écran = gauche image.
  assert.ok(b[0] < a[0] && b[1] < a[1], 'h doit diminuer quand on regarde à droite de l\'écran');
  assert.ok(d[2] > c[2] && d[3] > c[3], 'v doit augmenter quand on regarde vers le bas');
  assert.ok(Math.abs(a[8]) < 0.05 && Math.abs(a[9]) < 0.6, 'tête de face : lacet proche de zéro');
});
check('les iris sont rattachés au bon œil même si les numéros sont inversés', () => {
  const sim = new SimFace({ seed: 4, noise: 0, fixNoise: 0, sway: { pos: 0, ang: 0 } });
  const lm = sim.frame(100, 300);
  const f1 = extractFeatures(lm, IMG_W, IMG_H).f;
  const sw = lm.slice();
  [[LM.R_IRIS, LM.L_IRIS], ...LM.R_RING.map((r, i) => [r, LM.L_RING[i]])].forEach(([a, b]) => { const t = sw[a]; sw[a] = sw[b]; sw[b] = t; });
  const f2 = extractFeatures(sw, IMG_W, IMG_H).f;
  assert.ok(Math.abs(f1[0] - f2[0]) < 0.05 && Math.abs(f1[1] - f2[1]) < 0.05);
});
check('BlinkGate écarte un clignement bref et accepte un regard durablement baissé', () => {
  const gate = new BlinkGate();
  let t = 0; const step = (o) => gate.update(o, (t += 33));
  for (let i = 0; i < 40; i++) step(0.30);
  // clignement : 6 images presque fermées, puis réouverture
  let seen = 0; for (let i = 0; i < 6; i++) if (!step(0.05)) seen++;
  assert.equal(seen, 6, 'clignement vu sur ' + seen + '/6 images');
  let after = 0; for (let i = 0; i < 10; i++) if (step(0.30)) after++;
  assert.ok(after >= 6, 'réouverture acceptée : ' + after + '/10');
  // regard vers le bas : l'ouverture tombe au tiers et y reste ; refusée au début, acceptée ensuite
  const res = []; for (let i = 0; i < 60; i++) res.push(step(0.10));
  assert.ok(res.slice(0, 10).every((v) => !v), 'le début de la baisse est écarté');
  assert.ok(res.slice(30).every((v) => v), 'la baisse durable est acceptée après une seconde');
  // visage simulé : clignement détecté
  const sim = new SimFace({ seed: 5 }); const g2 = new BlinkGate();
  for (let i = 0; i < 40; i++) g2.update(extractFeatures(sim.frame(200, 400), IMG_W, IMG_H).open);
  sim.blink = 5; let closed = 0;
  for (let i = 0; i < 4; i++) if (!g2.update(extractFeatures(sim.frame(200, 400), IMG_W, IMG_H).open)) closed++;
  assert.ok(closed >= 3, 'clignement simulé vu : ' + closed + '/4');
});
check('téléphone tenu dans les quatre sens : mêmes mesures des yeux, visage droit, couché ou à l\'envers', () => {
  const sim = new SimFace({ seed: 8, noise: 0, fixNoise: 0, sway: { pos: 0, ang: 0 } });
  const lm = sim.frame(120, 700);
  const ref = extractFeatures(lm, IMG_W, IMG_H);
  // quart de tour de l'image : (x, y) -> (1 - y, x), largeur et hauteur échangées ; z reste en pixels
  const quarter = (pts, W, H) => pts.map((q) => ({ x: 1 - q.y, y: q.x, z: q.z * W / H }));
  let cur = lm, W = IMG_W, H = IMG_H;
  for (let k = 1; k <= 3; k++) {
    cur = quarter(cur, W, H); [W, H] = [H, W];
    const m = extractFeatures(cur, W, H);
    assert.ok(m, 'visage tourné de ' + 90 * k + '° : mesures obtenues');
    for (let j = 0; j < 8; j++) assert.ok(Math.abs(m.f[j] - ref.f[j]) < 1e-6, `mesure ${j} à ${90 * k}° : ${m.f[j]} au lieu de ${ref.f[j]}`);
    for (const j of [8, 9, 10]) assert.ok(Math.abs(m.f[j] - ref.f[j]) < 1e-6, `pose ${j} à ${90 * k}°`);
    assert.ok(Math.abs(distanceCm(m.irisPx, W, H) - distanceCm(ref.irisPx, IMG_W, IMG_H)) < 1e-6, 'distance inchangée');
    const quarterTurns = Math.round(m.turn / (Math.PI / 2));
    assert.equal(((quarterTurns % 4) + 4) % 4, k, 'sens du visage reconnu');
  }
});
check('FixationFilter : stable sur place, saut franc après 3 images ailleurs', () => {
  const f = new FixationFilter({ radius: 60, tau: 0.18, jumpN: 3 });
  let p;
  for (let i = 0; i < 30; i++) p = f.push(200 + (i % 2 ? 15 : -15), 300, i / 30);
  assert.ok(Math.abs(p[0] - 200) < 8, 'reste près de 200 : ' + p[0]);
  p = f.push(600, 700, 1.0); assert.ok(Math.abs(p[0] - 200) < 8, 'une image isolée est ignorée');
  p = f.push(605, 695, 1.03); p = f.push(598, 702, 1.06);
  assert.ok(Math.abs(p[0] - 600) < 10 && Math.abs(p[1] - 700) < 10, 'a sauté : ' + p);
});
check('pickZone : marge anti-clignotement sur les frontières', () => {
  assert.equal(pickZone(null, 10, 10, 3, 3, 300, 300), 0);
  assert.equal(pickZone(0, 105, 50, 3, 3, 300, 300), 0, 'juste après la frontière : on reste');
  assert.equal(pickZone(0, 125, 50, 3, 3, 300, 300), 1, 'nettement dans la case voisine : on change');
  assert.equal(pickZone(8, -50, 900, 3, 3, 300, 300), 6, 'hors écran : case la plus proche');
});
check('suggestGrid : cases d\'au moins trois fois l\'erreur, axe par axe', () => {
  const g = suggestGrid(57, 68, 752, 767);
  assert.deepEqual(g, { cols: 4, rows: 3 });
  assert.deepEqual(suggestGrid(500, 500, 412, 915), { cols: 2, rows: 2 });
  assert.deepEqual(suggestGrid(5, 5, 412, 915), { cols: 6, rows: 8 });
});
check('distanceCm : le visage simulé à 30 cm est vu à 30 cm', () => {
  const sim = new SimFace({ seed: 6, noise: 0, fixNoise: 0, sway: { pos: 0, ang: 0 }, dist: 30 });
  const m = extractFeatures(sim.frame(200, 400), IMG_W, IMG_H);
  const dcm = distanceCm(m.irisPx, IMG_W, IMG_H);
  assert.ok(Math.abs(dcm - 30) < 2.5, 'distance ' + dcm.toFixed(1));
  const far = new SimFace({ seed: 6, noise: 0, fixNoise: 0, sway: { pos: 0, ang: 0 }, dist: 55 });
  const dfar = distanceCm(extractFeatures(far.frame(200, 400), IMG_W, IMG_H).irisPx, IMG_W, IMG_H);
  assert.ok(Math.abs(dfar - 55) < 4, 'distance ' + dfar.toFixed(1));
});
check('calibrate donne l\'erreur en largeur et en hauteur', () => {
  const sim = new SimFace({ seed: 21 });
  const res = calibrate(runCalibration(sim));
  assert.ok(res.ok && res.cvErrX > 0 && res.cvErrY > 0 && res.cvErrX <= res.cvErr && res.cvErrY <= res.cvErr);
});
check('recalibration courte : centre et quatre coins suffisent, et il les faut tous', () => {
  const sim = new SimFace({ seed: 33 });
  const samples = runCalibration(sim);
  const full = calibrate(samples), quick = calibrateQuick(samples.filter((s) => s.g < QUICK_TARGETS));
  assert.ok(quick.ok && quick.quick && quick.nTargets === 5 && quick.lambda === 0.1 && quick.setName === 'yeux');
  const eFull = testError(sim, full.model, 150).mean, eQuick = testError(sim, quick.model, 150).mean;
  assert.ok(eQuick < 1.5 * eFull + 10, `courte ${eQuick.toFixed(0)} px contre complète ${eFull.toFixed(0)} px`);
  assert.ok(quick.check < 80, 'le centre est retrouvé depuis les coins : ' + quick.check.toFixed(0) + ' px');
  const sans = calibrateQuick(samples.filter((s) => s.g < QUICK_TARGETS && s.g !== 3));
  assert.ok(!sans.ok && sans.reason === 'cibles' && sans.nTargets === 4, 'un coin manquant doit faire échouer');
  // Regard resté au centre pendant tout l'exercice : le contrôle au centre doit s'en apercevoir.
  const still = [];
  CALIB_TARGETS.slice(0, QUICK_TARGETS).forEach(([fx, fy], g) => {
    for (let i = 0; i < 27; i++) { const m = extractFeatures(sim.frame(0.5 * sim.vw, 0.5 * sim.vh), IMG_W, IMG_H); still.push({ f: m.f, x: fx * sim.vw, y: fy * sim.vh, g }); }
  });
  const bad = calibrateQuick(still), side = Math.min(sim.vw, sim.vh);
  assert.ok(quick.fit < 0.2 * side, 'bonne calibration : le modèle retrouve à peu près ses cibles (' + quick.fit.toFixed(0) + ' px)');
  assert.ok(bad.ok && bad.fit > 0.25 * side, 'regard immobile : le modèle ne retrouve pas ses cibles (' + bad.fit.toFixed(0) + ' px), la page doit refuser');
});
check('tenue : rien quand la tête se balance, un signal quand elle se déplace, tourne ou recule', () => {
  const sim = new SimFace({ seed: 5 });
  const collect = (n = 40) => { const fs = []; for (let i = 0; i < n; i++) fs.push(extractFeatures(sim.frame(0.5 * sim.vw, 0.5 * sim.vh), IMG_W, IMG_H).f); return fs; };
  const ref = poseOf(collect(120));
  const same = poseChange(ref, poseOf(collect()));
  assert.ok(!same.moved && same.level < 0.5, 'tête en place : niveau ' + same.level.toFixed(2));
  const cases = [['décalée de 5 cm', { ty: 5 }, 'shift', 5, 1.2], ['tournée de 9°', { yaw: 9 }, 'rot', 9, 3], ['reculée de 8 cm', { tz: 8 }, 'dist', 8 / 30, 0.08]];
  for (const [label, off, key, want, tol] of cases) {
    sim.offset = { tx: 0, ty: 0, tz: 0, yaw: 0, pitch: 0, roll: 0, ...off };
    const c = poseChange(ref, poseOf(collect()));
    assert.ok(c.moved, `${label} : doit être signalée (niveau ${c.level.toFixed(2)})`);
    assert.ok(Math.abs(Math.abs(c[key]) - want) < tol, `${label} : mesuré ${c[key].toFixed(2)}, attendu ${want.toFixed(2)}`);
  }
  sim.offset = { tx: 0, ty: 1.5, tz: 0, yaw: 0, pitch: 2, roll: 0 };
  const small = poseChange(ref, poseOf(collect()));
  assert.ok(!small.moved, 'décalée de 1,5 cm et inclinée de 2° : pas de signal (niveau ' + small.level.toFixed(2) + ')');
  assert.equal(poseChange(null, ref), null);
  assert.ok(POSE_LIMITS.shift > 0 && POSE_LIMITS.rot > 0 && POSE_LIMITS.dist > 0);
});
check('mémoire des tenues : le mélange redonne le modèle d\'une calibration seule, et celui de deux réunies', () => {
  const simA = new SimFace({ seed: 41 }), simB = new SimFace({ seed: 42 });
  simB.offset = { tx: 0, ty: 4, tz: 0, yaw: 0, pitch: 0, roll: 0 };
  const a = runCalibration(simA), b = runCalibration(simB);
  const sel = [0, 1, 2, 3, 4, 5, 6, 7];
  const close = (m1, m2, tol = 1e-6) => m1.wx.every((v, j) => Math.abs(v - m2.wx[j]) < tol && Math.abs(m1.wy[j] - m2.wy[j]) < tol) && Math.abs(m1.mean[0] - m2.mean[0]) < 1e-6 && Math.abs(m1.mean[1] - m2.mean[1]) < 1e-6;
  const sa = ridgeStats(a, sel), sb = ridgeStats(b, sel);
  assert.ok(close(fitRidgeBlend([{ stats: sa, w: 1 }], 0.01), fitRidge(a, sel, 0.01)), 'une seule calibration');
  assert.ok(close(fitRidgeBlend([{ stats: sa, w: 1 }, { stats: sb, w: 1 }], 0.01), fitRidge([...a, ...b], sel, 0.01)), 'deux calibrations de même poids');
  assert.ok(close(fitRidgeBlend([{ stats: sa, w: 3 }, { stats: sb, w: 1 }], 0.01), fitRidge([...a, ...a, ...a, ...b], sel, 0.01)), 'poids 3 = compter trois fois');
  // blendModel : dans la tenue d'une calibration, c'est elle qui domine ; une seule entrée dans sa tenue redonne son modèle.
  const pa = poseOf(a.map((r) => r.f)), pb = poseOf(b.map((r) => r.f));
  const ea = { stats: sa, lambda: 0.01, pose: pa }, eb = { stats: sb, lambda: 0.01, pose: pb };
  const solo = blendModel([ea], pa);
  assert.ok(close(solo.model, fitRidge(a, sel, 0.01)) && solo.nearest === 0 && Math.abs(solo.lambda - 0.01) < 1e-12);
  const inA = blendModel([ea, eb], pa), inB = blendModel([ea, eb], pb);
  assert.ok(inA.levels[0] === 0 && inA.levels[1] > 1 && inB.levels[1] === 0 && inB.levels[0] > 1, 'écarts : ' + inA.levels.map((v) => v.toFixed(2)));
  assert.ok(poseWeight(0) / poseWeight(1) > 40, 'une tenue au seuil pèse bien moins que la tenue du moment');
  assert.equal(blendModel([], pa), null);
});
check('mémoire des tenues : deux tenues apprises servent entre les deux, sans rien coûter sur place', () => {
  // Trois têtes simulées identiques, à 0, 2 et 4 cm : on calibre à 0 et à 4, on essaie à 2 sans calibrer.
  const mk = (ty) => { const s = new SimFace({ seed: 77 }); s.offset = { tx: 0, ty, tz: 0, yaw: 0, pitch: 0, roll: 0 }; return s; };
  const s0 = mk(0), s4 = mk(4), s2 = mk(2);
  const c0 = calibrate(runCalibration(s0)), c4 = calibrate(runCalibration(s4));
  const pose = (sim) => { const fs = []; for (let i = 0; i < 40; i++) fs.push(extractFeatures(sim.frame(0.5 * sim.vw, 0.5 * sim.vh), IMG_W, IMG_H).f); return poseOf(fs); };
  const e0 = { stats: c0.stats, lambda: c0.lambdaYeux, pose: pose(s0) }, e4 = { stats: c4.stats, lambda: c4.lambdaYeux, pose: pose(s4) };
  const mid = pose(s2);
  const single = testError(s2, c0.model, 150).mean;
  const both = testError(s2, blendModel([e0, e4], mid).model, 150).mean;
  assert.ok(both < 0.6 * single, `à mi-chemin : ${both.toFixed(0)} px avec deux tenues, ${single.toFixed(0)} px avec une seule`);
  const home = testError(s0, c0.model, 150).mean, homeMem = testError(s0, blendModel([e0, e4], pose(s0)).model, 150).mean;
  assert.ok(homeMem < 1.25 * home + 5, `sur place : ${homeMem.toFixed(0)} px avec la mémoire, ${home.toFixed(0)} px sans`);
});

console.log('\n== Point mobile : la calibration apprend aussi sur lui ==');
// Le point mobile de la page : courbe de Lissajous 3:2, 20 secondes. Le regard simulé le suit avec le retard supposé.
function runPursuit(sim, { dur = 20000, follow = true, from = 0 } = {}) {
  const out = [], w = 2 * Math.PI / (dur / 1000);
  const pos = (t) => { const q = Math.min(Math.max(t, 0), dur) / 1000; return [sim.vw / 2 + 0.42 * sim.vw * Math.sin(3 * w * q), sim.vh / 2 + 0.43 * sim.vh * Math.sin(2 * w * q)]; };
  for (let t = from; t < dur; t += 33) {
    const [x, y] = pos(t - PURSUIT_LAG);
    const m = extractFeatures(follow ? sim.frame(x, y) : sim.frame(sim.vw / 2, sim.vh / 2), IMG_W, IMG_H);
    if (m && t > 600 && t < dur - 100) out.push({ f: m.f, x, y });
  }
  return out;
}
// Un œil de synthèse sans bruit, dont la sensibilité horizontale baisse vers le bas de l'écran (comme les vrais) :
// la bonne réponse contient un produit h·v, qu'un modèle droit ne peut pas rendre.
function bentEye(u, v) {
  const h = 0.8 * u * (1 - 0.3 * v), d = new Float64Array(N_DIRECT);
  d[0] = h + 0.02; d[1] = h - 0.02; d[2] = 0.5 * v; d[3] = 0.5 * v + 0.01; d[4] = -0.3 + 0.2 * v; d[5] = -0.3 + 0.2 * v; d[6] = 0.3 + 0.1 * v; d[7] = 0.3 + 0.1 * v;
  d[13] = 1;
  return { f: withProducts(d), x: 400 + 350 * u, y: 400 + 380 * v };
}
function bentData() {
  const samples = [], pursuit = [];
  CALIB_TARGETS.forEach(([fx, fy], g) => { for (let i = 0; i < 20; i++) samples.push({ ...bentEye(2 * fx - 1, 2 * fy - 1), g }); });
  for (let i = 0; i < 600; i++) { const t = 2 * Math.PI * i / 600; pursuit.push(bentEye(0.84 * Math.sin(3 * t), 0.86 * Math.sin(2 * t))); }
  return { samples, pursuit };
}
const errOn = (model, pts) => pts.reduce((a, q) => { const p = predict(model, q.f); return a + Math.hypot(p[0] - q.x, p[1] - q.y); }, 0) / pts.length;

check('les quatre produits suivent les mesures directes', () => {
  const d = Float64Array.from({ length: N_DIRECT }, (_, i) => 0.1 * (i + 1));
  const f = withProducts(d);
  assert.equal(f.length, N_DIRECT + 4);
  const h = (d[0] + d[1]) / 2, v = (d[2] + d[3]) / 2, u = (d[4] + d[5]) / 2;
  for (const [i, want] of [[14, h * v / 6], [15, h * h / 6], [16, v * v / 6], [17, h * u / 6]]) assert.ok(Math.abs(f[i] - want) < 1e-12, `mesure ${i}`);
  const m = extractFeatures(new SimFace({ seed: 3 }).frame(200, 300), IMG_W, IMG_H);
  assert.equal(m.f.length, N_DIRECT + 4);
  const g = withProducts(m.f.subarray(0, N_DIRECT));
  for (let i = 0; i < g.length; i++) assert.ok(Math.abs(g[i] - m.f[i]) < 1e-12, `image simulée, mesure ${i}`);
});

check('sans point mobile, la calibration est celle d\'avant : même épreuve, cible par cible', () => {
  const { samples } = bentData();
  const res = calibrate(samples);
  assert.ok(res.ok && res.pursuit === null && !('yeux+produits' in res.alt), 'ni point mobile, ni produits');
  // L'épreuve refaite à la main, en réapprenant sur les images elles-mêmes à chaque tour.
  let sum = 0;
  for (let g = 0; g < 13; g++) {
    const m = fitRidge(samples.filter((q) => q.g !== g), FEATURE_SETS[res.setName], res.lambda);
    const held = samples.filter((q) => q.g === g), ps = held.map((q) => predict(m, q.f));
    sum += Math.hypot(median(ps.map((p) => p[0])) - held[0].x, median(ps.map((p) => p[1])) - held[0].y) / 13;
  }
  assert.ok(Math.abs(sum - res.cvErr) < 1e-6, `${sum} contre ${res.cvErr}`);
  const direct = fitRidge(samples, FEATURE_SETS[res.setName], res.lambda);
  assert.ok(Math.abs(errOn(direct, samples) - errOn(res.model, samples)) < 1e-9);
});

check('œil dont la sensibilité baisse vers le bas : avec le point mobile, le modèle se courbe et l\'erreur fond', () => {
  const { samples, pursuit } = bentData();
  const plain = calibrate(samples), rich = calibrate(samples, { pursuit });
  assert.ok(rich.ok && rich.pursuit && rich.pursuit.used && rich.pursuit.n === pursuit.length, 'le point mobile doit servir');
  assert.equal(rich.setName, 'yeux+produits');
  assert.ok(Math.abs(rich.pursuit.cvWithout - plain.cvErr) < 1e-9 && Math.abs(rich.pursuit.cvWith - rich.cvErr) < 1e-9, 'les deux erreurs annoncées');
  assert.ok(rich.cvErr < 0.65 * plain.cvErr, `cible jamais vue : ${rich.cvErr.toFixed(1)} px avec, ${plain.cvErr.toFixed(1)} px sans`);
  // Regards jamais vus, partout dans l'écran.
  const fresh = [];
  for (let i = 0; i < 15; i++) for (let j = 0; j < 15; j++) fresh.push(bentEye(-0.9 + 1.8 * i / 14, -0.9 + 1.8 * j / 14));
  const a = errOn(plain.model, fresh), b = errOn(rich.model, fresh);
  console.log(`       cible jamais vue : ${plain.cvErr.toFixed(1)} px sans, ${rich.cvErr.toFixed(1)} px avec · regards jamais vus : ${a.toFixed(1)} px sans, ${b.toFixed(1)} px avec`);
  assert.ok(b < 0.7 * a, `regards jamais vus : ${b.toFixed(1)} px avec, ${a.toFixed(1)} px sans`);
});

// Le même calcul fait autrement : on ramène le point mobile sur la moyenne des points (mesures et cibles), puis on
// apprend le tout d'un bloc, chaque exercice pesant autant. C'est la définition de « la forme seule ».
function shapeByHand(samples, pursuit, sel, lambda) {
  const mean = (rows, f) => rows.reduce((a, q) => a + f(q), 0) / rows.length;
  const dims = samples[0].f.length;
  const df = Array.from({ length: dims }, (_, j) => mean(pursuit, (q) => q.f[j]) - mean(samples, (q) => q.f[j]));
  const dx = mean(pursuit, (q) => q.x) - mean(samples, (q) => q.x), dy = mean(pursuit, (q) => q.y) - mean(samples, (q) => q.y);
  const moved = pursuit.map((q) => ({ f: Float64Array.from(q.f, (v, j) => v - df[j]), x: q.x - dx, y: q.y - dy }));
  const part = (rows) => ({ stats: ridgeStats(rows, sel), w: 1 / rows.length });
  return fitRidgeBlend([part(samples), part(moved)], lambda);
}

check('le point mobile donne la forme, les points le décalage ; la mémoire des tenues reçoit le même mélange', () => {
  const { samples, pursuit } = bentData();
  const res = calibrate(samples, { pursuit });
  const want = shapeByHand(samples, pursuit, FEATURE_SETS[res.setName], res.lambda);
  const probe = [bentEye(0.3, -0.6), bentEye(-0.7, 0.8), bentEye(0, 0)];
  for (const q of probe) { const p = predict(res.model, q.f), w = predict(want, q.f); assert.ok(Math.hypot(p[0] - w[0], p[1] - w[1]) < 1e-6, 'modèle'); }
  // Le résumé gardé pour la mémoire redonne, seul, le modèle « yeux » fait du même mélange.
  const mem = blendModel([{ stats: res.stats, lambda: res.lambdaYeux, pose: null }], null).model;
  const yeux = shapeByHand(samples, pursuit, FEATURE_SETS.yeux, res.lambdaYeux);
  for (const q of probe) { const p = predict(mem, q.f), w = predict(yeux, q.f); assert.ok(Math.hypot(p[0] - w[0], p[1] - w[1]) < 1e-6, 'mémoire'); }
  assert.ok(Math.abs(res.stats.n - samples.length) < 1e-9, 'dans la mémoire, la calibration pèse comme ses points');
  // Sans changement entre les deux exercices, le modèle place le regard sur le point mobile, à peu de chose près.
  assert.ok(Math.hypot(...res.pursuit.offset) < 15, `décalage ${res.pursuit.offset.map((v) => v.toFixed(1))}`);
});

check('yeux qui changent d\'état entre les deux exercices : le modèle ne bouge pas, et la calibration le signale', () => {
  const { samples, pursuit } = bentData();
  const ref = calibrate(samples, { pursuit });
  // Pendant le point mobile, les paupières sont un peu plus basses : toutes les images en portent la trace.
  const droop = pursuit.map((q) => { const d = Float64Array.from(q.f.subarray(0, N_DIRECT)); d[4] += 0.12; d[5] += 0.12; d[6] -= 0.05; d[7] -= 0.05; d[2] += 0.04; d[3] += 0.04; return { f: withProducts(d), x: q.x, y: q.y }; });
  const res = calibrate(samples, { pursuit: droop });
  assert.ok(res.pursuit.used, 'le point mobile sert toujours');
  assert.equal(res.setName, ref.setName);
  // Sur les points fixes et ailleurs dans le même état, la réponse reste celle d'avant, à quelques pixels près
  // (les produits ne sont pas exactement invariants : h·paupière change un peu de forme).
  const fresh = [];
  for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) fresh.push(bentEye(-0.8 + 1.6 * i / 8, -0.8 + 1.6 * j / 8));
  const gap = fresh.reduce((a, q) => { const p = predict(res.model, q.f), w = predict(ref.model, q.f); return a + Math.hypot(p[0] - w[0], p[1] - w[1]); }, 0) / fresh.length;
  const a = errOn(ref.model, fresh), b = errOn(res.model, fresh);
  console.log(`       regards jamais vus : ${a.toFixed(1)} px sans changement d'état, ${b.toFixed(1)} px avec · écart moyen entre les deux modèles ${gap.toFixed(1)} px · décalage signalé (${res.pursuit.offset.map((v) => v.toFixed(0)).join(', ')}) px`);
  assert.ok(b < a + 6, `le modèle doit rester aussi bon : ${b.toFixed(1)} px contre ${a.toFixed(1)}`);
  // Et le décalage est signalé : vu par le modèle, le regard est plus bas que le point mobile.
  assert.ok(res.pursuit.offset[1] > 25, `décalage vertical ${res.pursuit.offset[1].toFixed(0)} px`);
  assert.ok(Math.hypot(...ref.pursuit.offset) < 15);
});

check('point mobile non suivi (le regard reste au centre) : il est écarté, le modèle est celui des points seuls', () => {
  const sim = new SimFace({ seed: 21, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 });
  const samples = runCalibration(sim), lazy = runPursuit(sim, { follow: false });
  const plain = calibrate(samples), res = calibrate(samples, { pursuit: lazy });
  assert.ok(res.pursuit && res.pursuit.used === false, 'écarté');
  assert.ok(res.pursuit.cvWith > res.pursuit.cvWithout, 'il aurait dégradé le résultat');
  assert.equal(res.setName, plain.setName); assert.equal(res.lambda, plain.lambda);
  assert.ok(Math.abs(res.cvErr - plain.cvErr) < 1e-9);
  const m = extractFeatures(sim.frame(150, 600), IMG_W, IMG_H), p = predict(res.model, m.f), q = predict(plain.model, m.f);
  assert.ok(Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-9, 'même modèle');
});

check('point mobile trop court (moins de 5 secondes d\'images) : on fait sans', () => {
  const sim = new SimFace({ seed: 22, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 });
  const samples = runCalibration(sim), short = runPursuit(sim).slice(0, PURSUIT_MIN - 1);
  const plain = calibrate(samples), res = calibrate(samples, { pursuit: short });
  assert.ok(res.ok && res.pursuit && res.pursuit.used === false && res.pursuit.cvWith === null && res.pursuit.n === short.length, JSON.stringify(res.pursuit));
  assert.ok(Math.abs(res.cvErr - plain.cvErr) < 1e-9 && res.setName === plain.setName, 'même résultat que sans lui');
});

for (const [name, opts] of [['écran plié', { seed: 31, vw: 412, vh: 915, cmPerPx: 0.0159 }], ['écran déplié', { seed: 32, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 }], ['écran déplié, à 45 cm, bruit ×2', { seed: 33, vw: 700, vh: 780, cmPerPx: 0.0194, dist: 45, noise: 2 }]]) {
  check(`visage simulé, ${name} : le point mobile sert et ne coûte rien`, () => {
    const sim = new SimFace(opts);
    const samples = runCalibration(sim), pursuit = runPursuit(sim);
    const plain = calibrate(samples), rich = calibrate(samples, { pursuit });
    assert.ok(rich.pursuit && rich.pursuit.used, 'le point mobile doit servir');
    const a = testError(sim, plain.model, 200).mean, b = testError(sim, rich.model, 200).mean;
    console.log(`       regards jamais vus : ${cm(a, sim)} sans, ${cm(b, sim)} avec (« ${rich.setName} », λ ${rich.lambda}) · annoncé ${cm(plain.cvErr, sim)} → ${cm(rich.cvErr, sim)}`);
    assert.ok(b < 1.1 * a + 3, `${b.toFixed(0)} px avec, ${a.toFixed(0)} px sans`);
  });
}

console.log('\n== Contrôle : des points jamais vus, regardés après la calibration ==');
check('six points de contrôle, loin des cibles de calibration et répartis autour du centre', () => {
  assert.equal(CONTROL_TARGETS.length, 6);
  for (const [x, y] of CONTROL_TARGETS) {
    assert.ok(x > 0.1 && x < 0.9 && y > 0.1 && y < 0.9, 'dans l\'écran, loin des bords');
    const near = Math.min(...CALIB_TARGETS.map(([cx, cy]) => Math.hypot(cx - x, cy - y)));
    assert.ok(near > 0.1, `(${x}, ${y}) est à ${near.toFixed(2)} d'une cible de calibration`);
  }
  const mx = CONTROL_TARGETS.reduce((a, q) => a + q[0], 0) / 6, my = CONTROL_TARGETS.reduce((a, q) => a + q[1], 0) / 6;
  assert.ok(Math.abs(mx - 0.5) < 1e-9 && Math.abs(my - 0.5) < 1e-9, 'centrés');
});

check('le contrôle retrouve l\'erreur d\'un modèle, et sépare le décalage du reste', () => {
  const sim = new SimFace({ seed: 41, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 });
  const res = calibrate(runCalibration(sim), { pursuit: runPursuit(sim) });
  const look = (shift) => {
    const out = [];
    CONTROL_TARGETS.forEach(([fx, fy], g) => {
      const x = Math.round(fx * sim.vw), y = Math.round(fy * sim.vh);
      for (let i = 0; i < 25; i++) { const m = extractFeatures(sim.frame(x + shift[0], y + shift[1]), IMG_W, IMG_H); if (m) out.push({ f: m.f, x, y, g }); }
    });
    return out;
  };
  const c = controlError(res.model, look([0, 0]));
  assert.ok(c && c.n === 6 && c.per.length === 6, 'six points jugés');
  assert.ok(c.err < 3 * res.cvErr + 10, `erreur au contrôle ${c.err.toFixed(0)} px pour ${res.cvErr.toFixed(0)} px annoncés`);
  // Le regard se pose 60 px à droite et 90 px plus bas que chaque point : le contrôle doit le dire.
  const d = controlError(res.model, look([60, 90]));
  assert.ok(Math.abs(d.offset[0] - c.offset[0] - 60) < 15 && Math.abs(d.offset[1] - c.offset[1] - 90) < 15, `décalage ${d.offset.map((v) => v.toFixed(0))} après ${c.offset.map((v) => v.toFixed(0))}`);
  assert.ok(d.err > c.err + 60, 'l\'erreur le voit');
  assert.ok(d.spread < c.spread + 15, `une fois le décalage ôté, le reste ne change guère : ${d.spread.toFixed(0)} px contre ${c.spread.toFixed(0)}`);
  console.log(`       annoncé ${res.cvErr.toFixed(0)} px · contrôle ${c.err.toFixed(0)} px (décalage ${c.offset.map((v) => v.toFixed(0)).join(', ')}) · regard décalé de (60, 90) : ${d.err.toFixed(0)} px, décalage vu (${d.offset.map((v) => v.toFixed(0)).join(', ')}), reste ${d.spread.toFixed(0)} px`);
});

check('contrôle avec moins de trois points exploitables : pas de verdict', () => {
  const sim = new SimFace({ seed: 42, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 });
  const res = calibrate(runCalibration(sim));
  const few = [];
  CONTROL_TARGETS.slice(0, 2).forEach(([fx, fy], g) => { for (let i = 0; i < 20; i++) { const m = extractFeatures(sim.frame(fx * sim.vw, fy * sim.vh), IMG_W, IMG_H); if (m) few.push({ f: m.f, x: fx * sim.vw, y: fy * sim.vh, g }); } });
  assert.equal(controlError(res.model, few), null);
  assert.equal(controlError(res.model, []), null);
});

console.log('\n== Chaîne complète sur visage simulé ==');
const scenarios = [
  { name: 'écran plié, téléphone à 30 cm', opts: { seed: 11, vw: 412, vh: 915, cmPerPx: 0.0159 } },
  { name: 'écran déplié, téléphone à 30 cm', opts: { seed: 12, vw: 700, vh: 780, cmPerPx: 0.0194, camY: -30 } },
  { name: 'écran déplié, posé à 45 cm, bruit ×2', opts: { seed: 13, vw: 700, vh: 780, cmPerPx: 0.0194, dist: 45, noise: 2 } },
];
for (const sc of scenarios) {
  const sim = new SimFace(sc.opts);
  const res = calibrate(runCalibration(sim));
  check(sc.name + ' : calibration réussie', () => assert.ok(res.ok && res.nTargets === 13));
  if (!res.ok) continue;
  const te = testError(sim, res.model);
  console.log(`       modèle « ${res.setName} », λ=${res.lambda} · estimation ${cm(res.cvErr, sim)} · mesuré ${cm(te.mean, sim)} (médiane ${cm(te.med, sim)}) · tremblement ${cm(res.jitter, sim)}`);
  console.log(`       validation croisée : yeux ${cm(res.alt.yeux, sim)}, yeux+tête ${cm(res.alt['yeux+tête'], sim)}`);
  check(sc.name + ' : erreur mesurée sous 2 cm', () => assert.ok(te.mean * sim.cmPerPx < 2.0, cm(te.mean, sim)));
  check(sc.name + ' : l\'estimation annoncée est du bon ordre (entre ×0,5 et ×3 du mesuré)', () => {
    const ratio = res.cvErr / te.mean; assert.ok(ratio > 0.5 && ratio < 3, 'rapport ' + ratio.toFixed(2));
  });

  // Sensibilité aux mouvements après la calibration (sans recalibrer).
  const moves = [
    ['tête décalée de 1 cm', (s) => { s.offset.tx = 1; }],
    ['tête tournée de 3°', (s) => { s.offset.yaw = 3; }],
    ['téléphone incliné de 2°', (s) => { s.cam.yaw = 2; }],
    ['recul de 3 cm', (s) => { s.offset.tz = 3; }],
  ];
  for (const [label, apply] of moves) {
    sim.offset = { tx: 0, ty: 0, tz: 0, yaw: 0, pitch: 0, roll: 0 }; sim.cam = { yaw: 0, pitch: 0 };
    apply(sim);
    const e = testError(sim, res.model, 120);
    console.log(`       ${label.padEnd(26)} -> ${cm(e.mean, sim)}`);
  }
}

console.log('\nVersion de la page');
check('le numéro de version est le même partout (page, programme, simulateur, version.json)', () => {
  const dir = new URL('../regard/', import.meta.url);
  const read = (f) => readFileSync(new URL(f, dir), 'utf8');
  const version = JSON.parse(read('version.json')).version;
  assert.ok(Number.isInteger(version) && version > 0, 'version.json doit contenir un entier');
  assert.match(read('app.js'), new RegExp(`const VERSION = ${version};`), 'app.js : const VERSION');
  const stamps = { 'index.html': 1, 'app.js': 2, 'sim.js': 1 };
  for (const [f, n] of Object.entries(stamps)) {
    const found = [...read(f).matchAll(/\.js\?v=(\d+)/g)].map((m) => Number(m[1]));
    assert.equal(found.length, n, `${f} : ${n} adresse(s) de fichier numérotée(s) attendue(s), ${found.length} trouvée(s)`);
    assert.ok(found.every((v) => v === version), `${f} : adresses en ?v=${found.join(', ')} au lieu de ${version}`);
  }
});

console.log(failures ? `\n${failures} test(s) en échec` : '\nTous les tests passent');
process.exit(failures ? 1 : 0);
