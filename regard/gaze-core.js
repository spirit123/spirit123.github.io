// gaze-core.js — le calcul du regard, sans DOM ni caméra.
// Partagé tel quel par la page (app.js) et par les tests (Node).
//
// Chaîne : repères du visage (MediaPipe, 478 points)
//          -> mesures par image (position de l'iris dans l'œil, paupières, pose de tête)
//          -> régression ridge apprise à la calibration (points fixes, puis point mobile)
//          -> point à l'écran, puis filtre de fixation.

// ---------------------------------------------------------------------------
// Repères utilisés (numérotation MediaPipe Face Landmarker).
// « R » et « L » désignent l'œil droit et l'œil gauche de la personne.
// ---------------------------------------------------------------------------
export const LM = {
  R_OUT: 33, R_IN: 133, R_UP: [159, 158, 160], R_LO: [145, 144, 153],
  R_IRIS: 468, R_RING: [469, 470, 471, 472],
  L_IN: 362, L_OUT: 263, L_UP: [386, 385, 387], L_LO: [374, 373, 380],
  L_IRIS: 473, L_RING: [474, 475, 476, 477],
  SIDE_R: 234, SIDE_L: 454, TOP: 10, CHIN: 152,
};

export const N_LANDMARKS = 478;

export const FEATURE_NAMES = [
  'hR', 'hL', 'vR', 'vL', 'upR', 'upL', 'loR', 'loL', // yeux et paupières
  'yaw', 'pitch', 'roll', 'cx', 'cy', 'sc',           // pose et position de la tête
  'h·v', 'h²', 'v²', 'h·up',                          // produits des moyennes des deux yeux (voir withProducts)
];
/** Nombre de mesures directes, celles qu'on lit sur l'image. Les suivantes s'en déduisent. */
export const N_DIRECT = 14;

// Échelles fixes : elles ramènent chaque mesure à un ordre de grandeur proche de 1
// pour un regard qui parcourt l'écran. Fixes (et non calculées sur les données) pour
// qu'une mesure presque constante pendant la calibration ne soit pas amplifiée.
const SCALE = [12, 12, 12, 12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 8];

export const FEATURE_SETS = {
  yeux: [0, 1, 2, 3, 4, 5, 6, 7],
  'yeux+tête': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
  'yeux+produits': [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17],
};

const LAMBDAS = [0.003, 0.01, 0.03, 0.1, 0.3, 1];
// Avec le point mobile, la calibration compte bien plus de positions du regard : un modèle moins lissé devient utile.
const LAMBDAS_RICH = [0.001, ...LAMBDAS];

/**
 * Ajoute aux 14 mesures directes quatre produits, pris sur la moyenne des deux yeux : h·v, h², v² et h·paupière du haut.
 * Ils laissent le modèle se courber : le regard ne déplace pas l'iris d'autant partout (moins dans les coins du bas,
 * où les paupières se referment). Treize cibles ne suffisent pas à régler ces termes ; avec le point mobile, si.
 * @param direct les 14 mesures directes, déjà à l'échelle
 * @returns Float64Array(18)
 */
export function withProducts(direct) {
  const f = new Float64Array(N_DIRECT + 4);
  for (let i = 0; i < N_DIRECT; i++) f[i] = direct[i];
  const h = (f[0] + f[1]) / 2, v = (f[2] + f[3]) / 2, u = (f[4] + f[5]) / 2;
  f[14] = h * v / 6; f[15] = h * h / 6; f[16] = v * v / 6; f[17] = h * u / 6;
  return f;
}

// ---------------------------------------------------------------------------
// Mesures par image
// ---------------------------------------------------------------------------
function eyeMeasure(a, b, up, lo, iris) {
  // a puis b : les deux coins de l'œil, toujours de la droite vers la gauche de la personne.
  // L'axe suit donc le visage, que l'image le montre droit, couché ou à l'envers.
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const w = Math.hypot(dx, dy);
  if (!(w > 6)) return null; // œil trop petit dans l'image pour mesurer quoi que ce soit
  const ex = dx / w, ey = dy / w;   // axe de l'œil
  const nx = -ey, ny = ex;          // sa normale, vers le bas de l'image
  const along = (p) => ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / w;
  const across = (p) => ((p[0] - a[0]) * nx + (p[1] - a[1]) * ny) / w;
  return { h: along(iris) - 0.5, v: across(iris), up: across(up), lo: across(lo), w, a, b, iris };
}

/**
 * Transforme les 478 repères d'une image en mesures pour la régression.
 * @param lm  tableau de {x, y, z} normalisés (sortie MediaPipe)
 * @param W,H taille de l'image caméra en pixels
 * @returns null si le visage est inexploitable, sinon
 *          { f: Float64Array(18), open, eyeW, irisPx, turn, eyes: [droit, gauche] }
 *          f : les 14 mesures directes, puis quatre produits (voir withProducts)
 *          turn : angle du visage dans l'image (0 = droit, ±π/2 = couché, π = à l'envers)
 */
export function extractFeatures(lm, W, H) {
  if (!lm || lm.length < N_LANDMARKS) return null;
  const p2 = (i) => [lm[i].x * W, lm[i].y * H];
  const p3 = (i) => [lm[i].x * W, lm[i].y * H, lm[i].z * W];
  const mean2 = (ids) => {
    let x = 0, y = 0;
    for (const i of ids) { x += lm[i].x * W; y += lm[i].y * H; }
    return [x / ids.length, y / ids.length];
  };
  const irisCentre = (c, ring) => {
    const r = mean2(ring), q = p2(c);
    return [(q[0] + r[0]) / 2, (q[1] + r[1]) / 2];
  };

  let iR = irisCentre(LM.R_IRIS, LM.R_RING);
  let iL = irisCentre(LM.L_IRIS, LM.L_RING);
  const rA = p2(LM.R_OUT), rB = p2(LM.R_IN), lA = p2(LM.L_IN), lB = p2(LM.L_OUT);
  const mR = [(rA[0] + rB[0]) / 2, (rA[1] + rB[1]) / 2];
  const mL = [(lA[0] + lB[0]) / 2, (lA[1] + lB[1]) / 2];
  // Chaque iris va avec l'œil le plus proche, quelle que soit la convention gauche/droite.
  const d = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  if (d(iR, mR) + d(iL, mL) > d(iR, mL) + d(iL, mR)) { const t = iR; iR = iL; iL = t; }

  const eR = eyeMeasure(rA, rB, mean2(LM.R_UP), mean2(LM.R_LO), iR);
  const eL = eyeMeasure(lA, lB, mean2(LM.L_UP), mean2(LM.L_LO), iL);
  if (!eR || !eL) return null;

  // Repère de la tête, à partir de quatre points du contour du visage (en 3D).
  // Axes du visage : X de la droite vers la gauche de la personne, Y du front vers le menton.
  const X = norm3(sub3(p3(LM.SIDE_L), p3(LM.SIDE_R)));
  const Yt = sub3(p3(LM.CHIN), p3(LM.TOP));
  const Z = norm3(cross3(X, Yt));
  const Y = cross3(Z, X);
  const yaw = Math.asin(Math.max(-1, Math.min(1, X[2])));
  const pitch = Math.asin(Math.max(-1, Math.min(1, Y[2])));
  // Roulis compté depuis le quart de tour le plus proche : le téléphone peut être tenu dans les quatre sens.
  const turn = Math.atan2(X[1], X[0]);
  const roll = turn - Math.round(turn / (Math.PI / 2)) * (Math.PI / 2);

  const cx = ((mR[0] + mL[0]) / 2 - W / 2) / W;
  const cy = ((mR[1] + mL[1]) / 2 - H / 2) / W;
  const sc = d(mR, mL) / W;

  const raw = [eR.h, eL.h, eR.v, eL.v, eR.up, eL.up, eR.lo, eL.lo, yaw, pitch, roll, cx, cy, sc];
  for (let i = 0; i < raw.length; i++) {
    if (!Number.isFinite(raw[i])) return null;
    raw[i] *= SCALE[i];
  }
  const f = withProducts(raw);
  const open = ((eR.lo - eR.up) + (eL.lo - eL.up)) / 2;
  // Diamètre horizontal de l'iris, en pixels de l'image (moyenne des deux yeux).
  const irisPx = (d(p2(LM.R_RING[0]), p2(LM.R_RING[2])) + d(p2(LM.L_RING[0]), p2(LM.L_RING[2]))) / 2;
  return { f, open, eyeW: (eR.w + eL.w) / 2, irisPx, turn, eyes: [eR, eL] };
}

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm3(a) { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; }

/**
 * Distance approximative entre les yeux et la caméra, en cm, d'après la taille de l'iris dans l'image.
 * Un iris humain mesure environ 11,7 mm. La focale est celle que suppose MediaPipe (champ vertical de 63°) :
 * avec une caméra plus grand-angle, la vraie distance est un peu plus courte.
 */
export function distanceCm(irisPx, W, H) {
  if (!(irisPx > 2)) return NaN;
  // La focale ne dépend pas du sens dans lequel on tient le téléphone : on la compte sur le grand côté de l'image.
  const focal = (Math.max(W, H) / 2) / Math.tan((63 / 2) * Math.PI / 180);
  return focal * 1.17 / irisPx;
}

// ---------------------------------------------------------------------------
// Clignements : on suit l'ouverture habituelle des yeux et on écarte les images
// où elle s'effondre.
// ---------------------------------------------------------------------------
export class BlinkGate {
  /**
   * Un clignement est bref ; regarder vers le bas referme aussi les paupières, mais durablement.
   * On compare donc l'ouverture à sa médiane sur la dernière seconde : une chute brève est un clignement,
   * une baisse qui dure devient la nouvelle référence.
   */
  constructor({ windowMs = 1200, ratio = 0.55, holdMs = 100 } = {}) {
    this.windowMs = windowMs; this.ratio = ratio; this.holdMs = holdMs;
    this.hist = []; this.t = 0; this.holdUntil = 0;
  }
  /** @param open ouverture des yeux ; @param tMs instant de l'image (à défaut : 33 ms après la précédente)
   *  @returns true si les yeux sont assez ouverts pour mesurer */
  update(open, tMs) {
    const t = tMs === undefined ? this.t + 33 : tMs;
    this.t = t;
    if (!(open > 0)) { this.holdUntil = t + this.holdMs; return false; }
    this.hist.push([t, open]);
    while (this.hist.length > 1 && t - this.hist[0][0] > this.windowMs) this.hist.shift();
    const ref = median(this.hist.map((h) => h[1]));
    if (open < this.ratio * ref) { this.holdUntil = t + this.holdMs; return false; }
    return t >= this.holdUntil;   // les quelques images où l'œil se rouvre sont écartées aussi
  }
}

// ---------------------------------------------------------------------------
// Régression ridge
// ---------------------------------------------------------------------------
function median(arr) {
  const a = Array.from(arr).sort((x, y) => x - y);
  const n = a.length;
  if (!n) return NaN;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

// Résout A·X = B pour A symétrique définie positive (Cholesky). A : d×d, B : d×m.
function solveSPD(A, B) {
  const d = A.length, m = B[0].length;
  const Lc = A.map((r) => r.slice());
  for (let j = 0; j < d; j++) {
    let s = Lc[j][j];
    for (let k = 0; k < j; k++) s -= Lc[j][k] * Lc[j][k];
    if (!(s > 1e-12)) s = 1e-12;
    const dj = Math.sqrt(s);
    Lc[j][j] = dj;
    for (let i = j + 1; i < d; i++) {
      let t = Lc[i][j];
      for (let k = 0; k < j; k++) t -= Lc[i][k] * Lc[j][k];
      Lc[i][j] = t / dj;
    }
  }
  const X = B.map((r) => r.slice());
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < d; i++) {
      let t = X[i][c];
      for (let k = 0; k < i; k++) t -= Lc[i][k] * X[k][c];
      X[i][c] = t / Lc[i][i];
    }
    for (let i = d - 1; i >= 0; i--) {
      let t = X[i][c];
      for (let k = i + 1; k < d; k++) t -= Lc[k][i] * X[k][c];
      X[i][c] = t / Lc[i][i];
    }
  }
  return X;
}

/**
 * @param samples [{f, x, y}]  f : mesures, (x, y) : cible à l'écran en px
 * @param sel     indices des mesures retenues
 * @param lambda  régularisation
 */
export function fitRidge(samples, sel, lambda) {
  const n = samples.length, d = sel.length;
  const mu = new Float64Array(d);
  let mx = 0, my = 0;
  for (const s of samples) {
    for (let j = 0; j < d; j++) mu[j] += s.f[sel[j]];
    mx += s.x; my += s.y;
  }
  for (let j = 0; j < d; j++) mu[j] /= n;
  mx /= n; my /= n;
  const A = Array.from({ length: d }, () => new Array(d).fill(0));
  const B = Array.from({ length: d }, () => [0, 0]);
  const v = new Float64Array(d);
  for (const s of samples) {
    for (let j = 0; j < d; j++) v[j] = s.f[sel[j]] - mu[j];
    const yx = s.x - mx, yy = s.y - my;
    for (let j = 0; j < d; j++) {
      const vj = v[j];
      B[j][0] += vj * yx; B[j][1] += vj * yy;
      const Aj = A[j];
      for (let k = 0; k <= j; k++) Aj[k] += vj * v[k];
    }
  }
  for (let j = 0; j < d; j++) {
    for (let k = 0; k <= j; k++) { A[j][k] /= n; A[k][j] = A[j][k]; }
    A[j][j] += lambda;
    B[j][0] /= n; B[j][1] /= n;
  }
  const Wm = solveSPD(A, B);
  return { sel: sel.slice(), mu, mean: [mx, my], wx: Wm.map((r) => r[0]), wy: Wm.map((r) => r[1]) };
}

export function predict(model, f) {
  let x = model.mean[0], y = model.mean[1];
  const { sel, mu, wx, wy } = model;
  for (let j = 0; j < sel.length; j++) {
    const v = f[sel[j]] - mu[j];
    x += wx[j] * v; y += wy[j] * v;
  }
  return [x, y];
}

// ---------------------------------------------------------------------------
// Calibration : nettoyage, choix du modèle par validation croisée, estimation
// de la précision.
// ---------------------------------------------------------------------------
function cleanTarget(rows) {
  // Écarte les images où l'iris est loin de sa position médiane pour cette cible
  // (œil encore en route, clignement partiel).
  if (rows.length < 4) return rows;
  const keep = new Array(rows.length).fill(true);
  for (const j of [0, 1, 2, 3]) {
    const med = median(rows.map((r) => r.f[j]));
    const mad = median(rows.map((r) => Math.abs(r.f[j] - med)));
    const tol = Math.max(3.5 * 1.4826 * mad, 0.02);
    rows.forEach((r, i) => { if (Math.abs(r.f[j] - med) > tol) keep[i] = false; });
  }
  return rows.filter((_, i) => keep[i]);
}

function groupByTarget(samples) {
  const map = new Map();
  for (const s of samples) {
    if (!map.has(s.g)) map.set(s.g, []);
    map.get(s.g).push(s);
  }
  return map;
}

// Point mobile : après les points fixes, un point parcourt l'écran et le regard le suit.
/** Retard (ms) entre la position du point mobile et ce que montre l'image : l'œil qui suit, plus la caméra. Mesuré sur 13 séances réelles. */
export const PURSUIT_LAG = 225;
/** Nombre d'images en dessous duquel le point mobile n'a pas été assez suivi pour servir (≈ 5 secondes). */
export const PURSUIT_MIN = 150;

function looError(parts, lambda, extra) {
  // Une cible entière est mise de côté à chaque tour, puis prédite par les autres.
  // parts : [{ rows, stats }], une entrée par cible ; extra : résumé des images du point mobile. Il reste toujours
  // dans l'apprentissage, où il n'apporte que la forme du modèle (voir shapeStats).
  const per = [];
  for (const held of parts) {
    const points = addStats(parts.filter((p) => p !== held).map((p) => p.stats));
    const m = fitRidgeBlend([{ stats: extra ? shapeStats(points, extra) : points, w: 1 }], lambda);
    const ps = held.rows.map((r) => predict(m, r.f));
    const px = median(ps.map((q) => q[0])), py = median(ps.map((q) => q[1]));
    const { g, x, y } = held.rows[0];
    per.push({ g, x, y, px, py, err: Math.hypot(px - x, py - y) });
  }
  const mean = per.reduce((a, p) => a + p.err, 0) / per.length;
  const ax = per.reduce((a, p) => a + Math.abs(p.px - p.x), 0) / per.length;
  const ay = per.reduce((a, p) => a + Math.abs(p.py - p.y), 0) / per.length;
  return { mean, ax, ay, per };
}

/** Somme de résumés (voir ridgeStats) : le résumé de toutes leurs images réunies. */
function addStats(list) {
  const d = list[0].sel.length;
  const st = { n: 0, sel: list[0].sel.slice(), sx: new Float64Array(d), sy: [0, 0], sxx: Array.from({ length: d }, () => new Float64Array(d)), sxy: Array.from({ length: d }, () => [0, 0]) };
  for (const a of list) {
    st.n += a.n; st.sy[0] += a.sy[0]; st.sy[1] += a.sy[1];
    for (let j = 0; j < d; j++) {
      st.sx[j] += a.sx[j]; st.sxy[j][0] += a.sxy[j][0]; st.sxy[j][1] += a.sxy[j][1];
      for (let k = 0; k < d; k++) st.sxx[j][k] += a.sxx[j][k];
    }
  }
  return st;
}

/**
 * Résumé d'une calibration faite de points fixes et d'un point mobile, où le point mobile n'apporte que la FORME du
 * modèle : comment le point à l'écran bouge quand les mesures bougent. Chaque exercice est centré sur sa propre
 * moyenne, les deux pèsent autant, et le DÉCALAGE (où tombe le point pour des mesures données) vient des points seuls.
 *
 * Pourquoi : d'un exercice à l'autre, les yeux ne sont pas dans le même état. Sur 15 séances réelles, ils sont un peu
 * moins ouverts pendant le point mobile que sur les points fixes (14 fois sur 15), et le modèle des points place alors
 * le regard 40 px trop bas en moyenne, jusqu'à 133 px. Apprendre le tout d'un bloc mélange ce décalage à la forme.
 * @returns un résumé qui, donné seul à fitRidgeBlend, rend ce modèle ; il pèse comme les points (n = points.n).
 */
export function shapeStats(points, mobile) {
  const d = points.sel.length, n = points.n;
  const mp = Array.from(points.sx, (v) => v / points.n), yp = [points.sy[0] / points.n, points.sy[1] / points.n];
  const mm = Array.from(mobile.sx, (v) => v / mobile.n), ym = [mobile.sy[0] / mobile.n, mobile.sy[1] / mobile.n];
  const st = { n, sel: points.sel.slice(), sx: Float64Array.from(mp, (v) => v * n), sy: [yp[0] * n, yp[1] * n], sxx: [], sxy: [] };
  for (let j = 0; j < d; j++) {
    const row = new Float64Array(d);
    for (let k = 0; k < d; k++) {
      const cov = ((points.sxx[j][k] / points.n - mp[j] * mp[k]) + (mobile.sxx[j][k] / mobile.n - mm[j] * mm[k])) / 2;
      row[k] = n * (cov + mp[j] * mp[k]);
    }
    st.sxx.push(row);
    const c0 = ((points.sxy[j][0] / points.n - mp[j] * yp[0]) + (mobile.sxy[j][0] / mobile.n - mm[j] * ym[0])) / 2;
    const c1 = ((points.sxy[j][1] / points.n - mp[j] * yp[1]) + (mobile.sxy[j][1] / mobile.n - mm[j] * ym[1])) / 2;
    st.sxy.push([n * (c0 + mp[j] * yp[0]), n * (c1 + mp[j] * yp[1])]);
  }
  return st;
}

/**
 * @param samples [{f, x, y, g}]  images des points fixes ; g : numéro de la cible
 * @param pursuit [{f, x, y}]     images du point mobile (option) ; (x, y) : où était le point PURSUIT_LAG ms plus tôt
 * @returns { ok, reason?, model, setName, lambda, cvErr, cvErrX, cvErrY, perTarget, jitter, nTargets, nSamples, alt, pursuit }
 *          cvErr : erreur moyenne en distance sur une cible fixe jamais vue ; cvErrX, cvErrY : en largeur et en hauteur.
 *          pursuit : null si l'appelant n'a pas donné de point mobile, sinon { n, used, cvWithout, cvWith, offset } :
 *          nombre d'images, s'il a servi, l'erreur du meilleur modèle sans lui et avec lui (cvWith : null s'il y
 *          avait trop peu d'images pour l'essayer), et offset [dx, dy] : où le modèle retenu place le regard par
 *          rapport au point mobile, en moyenne. Loin de zéro, c'est que les yeux ou la tenue ont changé entre les
 *          deux exercices.
 *
 * Le point mobile donne la forme du modèle, les points fixes son décalage (voir shapeStats). Mesuré sur 15 séances
 * réelles (trois tenues du téléphone) : l'erreur sur une cible fixe jamais vue passe de 71 à 56 px en moyenne, et
 * baisse dans chacune des 15. Le gain vient du nombre de positions du regard : 13 avec les points, des centaines
 * avec lui. Cette épreuve se passe pendant les points fixes : elle ne dit pas si le décalage tient ensuite.
 */
export function calibrate(samples, { minPerTarget = 6, minTargets = 7, pursuit = null } = {}) {
  const raw = groupByTarget(samples);
  const groups = new Map();
  for (const [g, rows] of raw) {
    const kept = cleanTarget(rows);
    if (kept.length >= minPerTarget) groups.set(g, kept);
  }
  if (groups.size < minTargets) {
    return { ok: false, reason: 'cibles', nTargets: groups.size };
  }
  const all = [];
  for (const rows of groups.values()) for (const r of rows) all.push(r);
  const extra = pursuit && pursuit.length >= PURSUIT_MIN ? pursuit : null;

  // Meilleur réglage de chaque jeu de mesures, sans puis avec le point mobile.
  const search = (rich) => {
    const best = {};
    for (const [name, sel] of Object.entries(FEATURE_SETS)) {
      if (name === 'yeux+produits' && !rich) continue; // treize cibles seules ne règlent pas ces termes
      const parts = [...groups.values()].map((rows) => ({ rows, stats: ridgeStats(rows, sel) }));
      const ex = rich ? ridgeStats(extra, sel) : null;
      for (const lambda of rich ? LAMBDAS_RICH : LAMBDAS) {
        const cv = looError(parts, lambda, ex);
        if (!best[name] || cv.mean < best[name].cv.mean) best[name] = { name, sel, lambda, cv, ex };
      }
    }
    // La pose de tête n'entre que si elle apporte un gain net : rien dans une
    // calibration tête immobile ne permet de vérifier qu'elle aidera quand on bouge.
    let pick = best.yeux;
    if (best['yeux+produits'] && best['yeux+produits'].cv.mean < pick.cv.mean) pick = best['yeux+produits'];
    if (best['yeux+tête'].cv.mean < 0.9 * pick.cv.mean) pick = best['yeux+tête'];
    return { best, pick };
  };
  const plain = search(false), rich = extra ? search(true) : null;
  // Le point mobile sert, sauf s'il dégrade nettement l'erreur sur les points fixes : c'est qu'il n'a pas été suivi.
  const used = !!rich && !(plain.pick.cv.mean < 0.9 * rich.pick.cv.mean);
  const { best, pick } = used ? rich : plain;

  const pointStats = (sel) => ridgeStats(all, sel);
  const model = used
    ? fitRidgeBlend([{ stats: shapeStats(pointStats(pick.sel), pick.ex), w: 1 }], pick.lambda)
    : fitRidge(all, pick.sel, pick.lambda);
  // Où le modèle retenu place-t-il le regard par rapport au point mobile, en moyenne ?
  let offset = null;
  if (extra) {
    offset = [0, 0];
    for (const q of extra) { const p = predict(model, q.f); offset[0] += (p[0] - q.x) / extra.length; offset[1] += (p[1] - q.y) / extra.length; }
  }

  // Tremblement : dispersion des prédictions image par image autour d'une même cible.
  const spreads = [];
  for (const rows of groups.values()) {
    const ps = rows.map((r) => predict(model, r.f));
    const cx = ps.reduce((a, p) => a + p[0], 0) / ps.length;
    const cy = ps.reduce((a, p) => a + p[1], 0) / ps.length;
    spreads.push(Math.sqrt(ps.reduce((a, p) => a + (p[0] - cx) ** 2 + (p[1] - cy) ** 2, 0) / ps.length));
  }

  // Pour la mémoire des tenues : le résumé des images vues par le modèle « yeux » seul, et son réglage.
  // Avec le point mobile, c'est le même mélange que pour le modèle : sa forme, et le décalage des points.
  const yeux = FEATURE_SETS.yeux;
  const stats = used ? shapeStats(pointStats(yeux), best.yeux.ex) : pointStats(yeux);

  return {
    ok: true, model, setName: pick.name, lambda: pick.lambda,
    cvErr: pick.cv.mean, cvErrX: pick.cv.ax, cvErrY: pick.cv.ay, perTarget: pick.cv.per, jitter: median(spreads),
    nTargets: groups.size, nSamples: all.length,
    alt: Object.fromEntries(Object.entries(best).map(([name, b]) => [name, b.cv.mean])),
    pursuit: pursuit ? { n: pursuit.length, used, cvWithout: plain.pick.cv.mean, cvWith: rich ? rich.pick.cv.mean : null, offset } : null,
    stats, lambdaYeux: best.yeux.lambda,
  };
}

/** Nombre de cibles de la recalibration courte : les premières de CALIB_TARGETS, le centre puis les quatre coins. */
export const QUICK_TARGETS = 5;

/**
 * Recalibration courte, sur le centre et les quatre coins : modèle « yeux », λ fixe.
 * Mesuré sur trois séances réelles (caméra en bas) : au milieu de l'écran, ces 5 cibles donnent la même précision
 * que 9 ou 13 (≈ 50 px), à condition de ne pas laisser la validation croisée choisir λ : avec si peu de cibles,
 * elle n'a que des coins à mettre de côté et choisit mal (λ = 1 double l'erreur).
 * La précision n'est donc pas mesurée ici ; l'appelant garde celle de la dernière calibration complète.
 * @returns { ok, reason?, quick: true, model, setName, lambda, check, fit, jitter, nTargets, nSamples }
 *          Deux contrôles, en pixels, pour repérer une calibration ratée (c'est l'appelant qui tranche) :
 *          check : écart au centre d'un modèle appris sur les seuls coins (regard arrivé en retard sur les points) ;
 *          fit : écart moyen entre chaque cible et ce que le modèle en dit (regard resté immobile : le modèle
 *          ramène tout au milieu, et les coins sont à une demi-diagonale).
 */
export function calibrateQuick(samples, { minPerTarget = 6, lambda = 0.1 } = {}) {
  const groups = new Map();
  for (const [g, rows] of groupByTarget(samples)) {
    const kept = cleanTarget(rows);
    if (kept.length >= minPerTarget) groups.set(g, kept);
  }
  // Il faut les cinq : sans un coin, le modèle devrait deviner tout un bord de l'écran.
  if (groups.size < QUICK_TARGETS || !groups.has(0)) return { ok: false, reason: 'cibles', nTargets: groups.size };
  const sel = FEATURE_SETS.yeux;
  const all = [], corners = [];
  for (const [g, rows] of groups) for (const r of rows) { all.push(r); if (g !== 0) corners.push(r); }
  const model = fitRidge(all, sel, lambda);
  const centre = groups.get(0), mc = fitRidge(corners, sel, lambda);
  const pc = centre.map((r) => predict(mc, r.f));
  const check = Math.hypot(median(pc.map((p) => p[0])) - centre[0].x, median(pc.map((p) => p[1])) - centre[0].y);
  const spreads = [];
  let fit = 0;
  for (const rows of groups.values()) {
    const ps = rows.map((r) => predict(model, r.f));
    const cx = ps.reduce((a, p) => a + p[0], 0) / ps.length;
    const cy = ps.reduce((a, p) => a + p[1], 0) / ps.length;
    spreads.push(Math.sqrt(ps.reduce((a, p) => a + (p[0] - cx) ** 2 + (p[1] - cy) ** 2, 0) / ps.length));
    fit += Math.hypot(median(ps.map((p) => p[0])) - rows[0].x, median(ps.map((p) => p[1])) - rows[0].y) / groups.size;
  }
  return {
    ok: true, quick: true, model, setName: 'yeux', lambda, check, fit, jitter: median(spreads), nTargets: groups.size, nSamples: all.length,
    stats: ridgeStats(all, sel), lambdaYeux: lambda,
  };
}

// ---------------------------------------------------------------------------
// Tenue : la calibration vaut pour une position du visage devant la caméra.
// ---------------------------------------------------------------------------
// Mesuré sur des séances réelles : un visage décalé de 2 cm et tourné de 3° garde la précision (63 à 71 px contre 60) ;
// décalé de 4 à 6 cm, l'erreur double (105 à 129 px). Pendant l'exercice « tête », elle reste proche de la normale
// jusqu'à 3 à 5° de rotation, puis grimpe. Les seuils sont donc indicatifs, placés entre ces deux régimes.
export const POSE_LIMITS = { rot: 5, shift: 3, dist: 0.15 };
const EYES_CM = 6.3; // écart moyen entre les yeux d'un adulte : sert d'étalon pour convertir en centimètres

/** Pose de la tête vue par la caméra : médiane, sur une liste de mesures f, du lacet, du tangage (radians), de la position et de la taille. */
export function poseOf(fs) {
  if (!fs || !fs.length) return null;
  const col = (j, k) => median(fs.map((f) => f[j])) / k;
  return { yaw: col(8, SCALE[8]), pitch: col(9, SCALE[9]), cx: col(11, SCALE[11]), cy: col(12, SCALE[12]), sc: col(13, SCALE[13]) };
}

/**
 * Écart entre la pose de la calibration (ref) et la pose actuelle (cur).
 * @returns { rot, shift, dist, level, moved }  rot : rotation de la tête (degrés) ; shift : déplacement du visage
 *          devant la caméra (cm) ; dist : variation relative de la distance ; level : le plus grand des trois,
 *          rapporté à son seuil (1 = au seuil) ; moved : level ≥ 1.
 */
export function poseChange(ref, cur) {
  if (!ref || !cur || !(ref.sc > 0) || !(cur.sc > 0)) return null;
  const deg = 180 / Math.PI;
  const rot = Math.max(Math.abs(cur.yaw - ref.yaw), Math.abs(cur.pitch - ref.pitch)) * deg;
  const shift = Math.hypot(cur.cx - ref.cx, cur.cy - ref.cy) / ref.sc * EYES_CM;
  const dist = ref.sc / cur.sc - 1; // le visage paraît plus petit quand il s'éloigne
  const level = Math.max(rot / POSE_LIMITS.rot, shift / POSE_LIMITS.shift, Math.abs(dist) / POSE_LIMITS.dist);
  return { rot, shift, dist, level, moved: level >= 1 };
}

// ---------------------------------------------------------------------------
// Mémoire des tenues : plusieurs calibrations, mélangées selon la tenue du moment
// ---------------------------------------------------------------------------
// Mesuré sur quatre séances réelles, dans quatre tenues : un modèle appris dans une seule tenue perd vite ailleurs
// (74 à 117 px), un modèle nourri de trois tenues tient dans une quatrième située entre elles (59 à 70 px, contre 56 à 61
// sur place). En pesant chaque calibration selon la ressemblance de sa tenue avec la tenue actuelle, on ne perd rien là
// où l'on a calibré, et l'on garde ce bénéfice entre deux tenues apprises.

/** Résumé d'une calibration, suffisant pour refaire la régression : des sommes, pas les images. */
export function ridgeStats(samples, sel = FEATURE_SETS.yeux) {
  const d = sel.length;
  const st = { n: 0, sel: sel.slice(), sx: new Float64Array(d), sy: [0, 0], sxx: Array.from({ length: d }, () => new Float64Array(d)), sxy: Array.from({ length: d }, () => [0, 0]) };
  const v = new Float64Array(d);
  for (const s of samples) {
    for (let j = 0; j < d; j++) v[j] = s.f[sel[j]];
    st.n++; st.sy[0] += s.x; st.sy[1] += s.y;
    for (let j = 0; j < d; j++) {
      st.sx[j] += v[j]; st.sxy[j][0] += v[j] * s.x; st.sxy[j][1] += v[j] * s.y;
      for (let k = 0; k <= j; k++) st.sxx[j][k] += v[j] * v[k];
    }
  }
  for (let j = 0; j < d; j++) for (let k = 0; k < j; k++) st.sxx[k][j] = st.sxx[j][k];
  return st;
}

/**
 * Régression sur plusieurs résumés pondérés. Avec un seul résumé de poids 1, c'est exactement fitRidge sur ses images.
 * @param parts [{ stats, w }]  w : poids de la calibration (toutes ses images pèsent w)
 */
export function fitRidgeBlend(parts, lambda) {
  const sel = parts[0].stats.sel, d = sel.length;
  let N = 0;
  const mu = new Float64Array(d), my = [0, 0];
  for (const { stats, w } of parts) {
    N += w * stats.n; my[0] += w * stats.sy[0]; my[1] += w * stats.sy[1];
    for (let j = 0; j < d; j++) mu[j] += w * stats.sx[j];
  }
  for (let j = 0; j < d; j++) mu[j] /= N;
  my[0] /= N; my[1] /= N;
  const A = Array.from({ length: d }, () => new Array(d).fill(0));
  const B = Array.from({ length: d }, () => [0, 0]);
  for (const { stats, w } of parts) {
    for (let j = 0; j < d; j++) {
      B[j][0] += w * stats.sxy[j][0]; B[j][1] += w * stats.sxy[j][1];
      for (let k = 0; k < d; k++) A[j][k] += w * stats.sxx[j][k];
    }
  }
  for (let j = 0; j < d; j++) {
    for (let k = 0; k < d; k++) A[j][k] = A[j][k] / N - mu[j] * mu[k];
    A[j][j] += lambda;
    B[j][0] = B[j][0] / N - mu[j] * my[0]; B[j][1] = B[j][1] / N - mu[j] * my[1];
  }
  const Wm = solveSPD(A, B);
  return { sel: sel.slice(), mu, mean: my, wx: Wm.map((r) => r[0]), wy: Wm.map((r) => r[1]) };
}

/** Poids d'une calibration gardée : fort quand sa tenue est celle du moment (écart 0), faible au-delà du seuil (écart 1). */
export function poseWeight(level) { return 1 / (0.02 + level * level); }

/**
 * Modèle du moment, à partir des calibrations gardées et de la tenue actuelle.
 * @param entries [{ stats, lambda, pose }]  une entrée par calibration gardée
 * @param cur     tenue actuelle (poseOf) ; absente, toutes les calibrations pèsent pareil
 * @returns { model, nearest, levels, lambda }  nearest : écart à la tenue apprise la plus proche (1 = seuil)
 */
export function blendModel(entries, cur) {
  if (!entries || !entries.length) return null;
  const levels = entries.map((e) => { const c = cur && poseChange(e.pose, cur); return c ? c.level : 0; });
  const parts = entries.map((e, i) => ({ stats: e.stats, w: poseWeight(levels[i]) }));
  // Le réglage suit les calibrations qui pèsent : une seule entrée dans sa propre tenue, et l'on retrouve exactement
  // son modèle. Loin de toute tenue apprise, on lisse davantage : mesuré, cela aide à tenir ailleurs (97 → 90 px avec
  // une seule tenue en mémoire) sans rien coûter sur place.
  let num = 0, den = 0;
  parts.forEach((p, i) => { num += p.w * p.stats.n * entries[i].lambda; den += p.w * p.stats.n; });
  const nearest = Math.min(...levels);
  const lambda = num / den + 0.05 * Math.min(1, nearest * nearest);
  return { model: fitRidgeBlend(parts, lambda), nearest, levels, lambda };
}

// ---------------------------------------------------------------------------
// Filtre de fixation : stable tant que le regard reste posé, saut franc quand
// il part ailleurs.
// ---------------------------------------------------------------------------
export class FixationFilter {
  /**
   * @param radius rayon (px) en dessous duquel un écart est traité comme du bruit
   * @param tau    constante de temps du lissage pendant une fixation (s)
   * @param jumpN  nombre d'images consécutives hors du rayon pour valider un saut
   */
  constructor({ radius = 80, tau = 0.18, jumpN = 3 } = {}) {
    this.radius = radius; this.tau = tau; this.jumpN = jumpN;
    this.reset();
  }
  reset() { this.x = NaN; this.y = NaN; this.t = 0; this.out = []; }
  push(x, y, tSec) {
    if (Number.isNaN(this.x)) { this.x = x; this.y = y; this.t = tSec; return [x, y]; }
    const dt = Math.min(Math.max(tSec - this.t, 0.001), 0.25);
    this.t = tSec;
    if (Math.hypot(x - this.x, y - this.y) <= this.radius) {
      this.out.length = 0;
      const a = 1 - Math.exp(-dt / this.tau);
      this.x += a * (x - this.x); this.y += a * (y - this.y);
    } else {
      this.out.push([x, y]);
      if (this.out.length >= this.jumpN) {
        this.x = median(this.out.map((p) => p[0]));
        this.y = median(this.out.map((p) => p[1]));
        this.out.length = 0;
      }
    }
    return [this.x, this.y];
  }
}

// ---------------------------------------------------------------------------
// Zones : case regardée, avec une marge pour ne pas clignoter sur les frontières.
// ---------------------------------------------------------------------------
export function pickZone(prev, x, y, cols, rows, W, H, margin = 0.14) {
  const cw = W / cols, ch = H / rows;
  const c = Math.min(cols - 1, Math.max(0, Math.floor(x / cw)));
  const r = Math.min(rows - 1, Math.max(0, Math.floor(y / ch)));
  const z = r * cols + c;
  if (prev == null || prev < 0 || prev >= cols * rows || z === prev) return z;
  // On ne quitte la case précédente que si le point en est sorti nettement.
  const pc = prev % cols, pr = Math.floor(prev / cols);
  const mx = cw * margin, my = ch * margin;
  const inside = x >= pc * cw - mx && x <= (pc + 1) * cw + mx && y >= pr * ch - my && y <= (pr + 1) * ch + my;
  return inside ? prev : z;
}

/** Positions des 13 cibles de calibration, en fractions de l'écran, dans l'ordre de passage. */
export const CALIB_TARGETS = [
  [0.5, 0.5],
  [0.08, 0.07], [0.92, 0.93], [0.92, 0.07], [0.08, 0.93],
  [0.5, 0.07], [0.5, 0.93], [0.08, 0.5], [0.92, 0.5],
  [0.29, 0.285], [0.71, 0.715], [0.71, 0.285], [0.29, 0.715],
];

/**
 * Points du contrôle, en fraction de l'écran : six endroits où la calibration n'a rien montré, entre ses cibles,
 * répartis autour du centre. Ils viennent après le point mobile, et ne servent pas au modèle : ils le jugent.
 */
export const CONTROL_TARGETS = [
  [0.185, 0.18], [0.605, 0.39], [0.815, 0.18],
  [0.395, 0.61], [0.815, 0.82], [0.185, 0.82],
];

/**
 * Juge un modèle sur les points du contrôle : des cibles fixes qu'il n'a jamais vues, regardées plus tard.
 * Contrairement à l'épreuve « cible mise de côté », celle-ci voit ce qui a changé depuis la calibration.
 * @param samples [{f, x, y, g}] images des points du contrôle
 * @returns null s'il y a moins de trois points exploitables, sinon { n, err, offset: [dx, dy], spread, per } :
 *          err : erreur moyenne en distance ; offset : décalage moyen (prédit − cible) ; spread : erreur moyenne une
 *          fois ce décalage ôté ; per : [{ g, x, y, px, py, err }].
 */
export function controlError(model, samples, { minPerTarget = 6 } = {}) {
  const per = [];
  for (const rows of groupByTarget(samples).values()) {
    const kept = cleanTarget(rows);
    if (kept.length < minPerTarget) continue;
    const ps = kept.map((r) => predict(model, r.f));
    const px = median(ps.map((q) => q[0])), py = median(ps.map((q) => q[1]));
    const { g, x, y } = kept[0];
    per.push({ g, x, y, px, py, err: Math.hypot(px - x, py - y) });
  }
  if (per.length < 3) return null;
  const n = per.length, mean = (f) => per.reduce((a, p) => a + f(p), 0) / n;
  const offset = [mean((p) => p.px - p.x), mean((p) => p.py - p.y)];
  return { n, err: mean((p) => p.err), offset, spread: mean((p) => Math.hypot(p.px - p.x - offset[0], p.py - p.y - offset[1])), per };
}

/**
 * Suggère une grille dont chaque case fait au moins trois fois l'erreur moyenne, axe par axe.
 * Sur de vraies données, la largeur est nettement plus précise que la hauteur : d'où des cases plus hautes que larges.
 */
export function suggestGrid(errX, errY, W, H) {
  const cols = Math.min(6, Math.max(2, Math.floor(W / Math.max(errX * 3, 40))));
  const rows = Math.min(8, Math.max(2, Math.floor(H / Math.max(errY * 3, 40))));
  return { cols, rows };
}

export { median };
