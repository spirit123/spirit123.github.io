// sim.js — un visage simulé, pour tester le calcul sans caméra.
// Chargé seulement par les tests et par la page ouverte avec « ?sim ».
//
// Modèle géométrique simple : une tête rigide, deux globes oculaires qui visent un
// point de l'écran, des paupières qui suivent le regard vertical, une caméra à
// sténopé au-dessus de l'écran, et du bruit sur chaque repère.
// Repère caméra : x vers la droite de l'image, y vers le bas, z vers la personne (cm).

import { LM, N_LANDMARKS } from './gaze-core.js?v=16';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rot(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  const Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]];
  const Rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]];
  const Rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]];
  return mm(Ry, mm(Rx, Rz));
}
function mm(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j];
  return C;
}
function mv(A, v) {
  return [A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2], A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2], A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]];
}
function tr(A) { return [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]]; }
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const unit = (a) => { const n = Math.hypot(a[0], a[1], a[2]); return [a[0] / n, a[1] / n, a[2] / n]; };
const DEG = Math.PI / 180;

export class SimFace {
  constructor(opts = {}) {
    const o = {
      seed: 1,
      imgW: 480, imgH: 640, fovV: 63,          // image caméra et champ vertical (degrés)
      cmPerPx: 0.0159,                         // taille d'un pixel CSS à l'écran
      vw: 412, vh: 915,                        // fenêtre en pixels CSS
      camX: null, camY: -35,                   // position de la caméra dans la fenêtre (px CSS)
      dist: 30,                                // distance yeux-écran (cm)
      sway: { pos: 0.15, ang: 0.4 },           // balancement naturel : écart type en cm et en degrés
      noise: 1,                                // multiplicateur du bruit des repères
      fixNoise: 0.35,                          // imprécision de la fixation (degrés)
      ...opts,
    };
    Object.assign(this, o);
    if (this.camX == null) this.camX = this.vw / 2;
    this.rand = mulberry32(o.seed);
    this.f = (this.imgH / 2) / Math.tan((this.fovV / 2) * DEG);
    this.offset = { tx: 0, ty: 0, tz: 0, yaw: 0, pitch: 0, roll: 0 }; // déplacement volontaire de la tête
    this.cam = { yaw: 0, pitch: 0 };                                  // inclinaison du téléphone
    this.swayState = [0, 0, 0, 0, 0, 0];
    this.slow = new Map();
    this.blink = 0;
  }

  setViewport(vw, vh) { this.vw = vw; this.vh = vh; if (this.camXAuto !== false) this.camX = vw / 2; }

  gauss() {
    let u = 0, v = 0;
    while (u === 0) u = this.rand();
    v = this.rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  screenToCam(sx, sy) {
    return [-(sx - this.camX) * this.cmPerPx, (sy - this.camY) * this.cmPerPx, 0];
  }

  /** Repères simulés pour une personne qui fixe le point (sx, sy) de la fenêtre. */
  frame(sx, sy) {
    const k = this.noise;
    // Balancement lent de la tête (processus AR(1)).
    const rho = 0.98, q = Math.sqrt(1 - rho * rho);
    for (let i = 0; i < 6; i++) this.swayState[i] = rho * this.swayState[i] + q * this.gauss();
    const s = this.swayState, sw = this.sway, off = this.offset;
    const centre = this.screenToCam(this.vw / 2, this.vh / 2);
    let t = [
      centre[0] + off.tx + s[0] * sw.pos,
      centre[1] + off.ty + s[1] * sw.pos,
      this.dist + off.tz + s[2] * sw.pos,
    ];
    let R = rot(off.yaw * DEG + s[3] * sw.ang * DEG, off.pitch * DEG + s[4] * sw.ang * DEG, off.roll * DEG + s[5] * sw.ang * DEG * 0.5);
    // Inclinaison du téléphone : la tête est vue depuis une caméra tournée.
    if (this.cam.yaw || this.cam.pitch) {
      const Rc = tr(rot(this.cam.yaw * DEG, this.cam.pitch * DEG, 0));
      t = mv(Rc, t); R = mm(Rc, R);
    }
    const Rt = tr(R);

    // Point réellement fixé : la cible, plus l'imprécision de la fixation.
    const fix = this.fixNoise * DEG * this.dist;
    const target = add(this.screenToCam(sx, sy), [this.gauss() * fix, this.gauss() * fix, 0]);

    const lm = new Array(N_LANDMARKS);
    for (let i = 0; i < N_LANDMARKS; i++) lm[i] = { x: 0.5, y: 0.5, z: 0 };
    const put = (idx, ph, sigma) => {
      const pw = add(mv(R, ph), t);
      // Bruit blanc + dérive lente propre à chaque repère.
      let st = this.slow.get(idx);
      if (!st) { st = [0, 0]; this.slow.set(idx, st); }
      st[0] = 0.9 * st[0] + 0.436 * this.gauss();
      st[1] = 0.9 * st[1] + 0.436 * this.gauss();
      const u = this.imgW / 2 + this.f * pw[0] / pw[2] + (this.gauss() + 0.6 * st[0]) * sigma * k;
      const v = this.imgH / 2 + this.f * pw[1] / pw[2] + (this.gauss() + 0.6 * st[1]) * sigma * k;
      const z = this.f * (pw[2] - t[2]) / t[2] + this.gauss() * 1.5 * k;
      lm[idx] = { x: u / this.imgW, y: v / this.imgH, z: z / this.imgW };
    };

    if (this.blink > 0) this.blink--;
    const closed = this.blink > 0 ? 0.85 : 0;

    const eye = (ex, side, ids) => {
      const Eh = [ex, 0, 0];
      const Ew = add(mv(R, Eh), t);
      let g = mv(Rt, unit(sub(target, Ew)));            // direction du regard dans le repère de la tête
      // Angle kappa : l'axe optique de l'œil s'écarte de l'axe visuel (vers la tempe).
      const kap = rot(side * 5 * DEG, 1.5 * DEG, 0);
      g = mv(kap, g);
      const r = 1.2 * 0.92;                             // rayon utile × gain du repère d'iris
      const ic = add(Eh, [g[0] * r, g[1] * r, g[2] * r]);
      put(ids.iris, ic, 0.25);
      const rr = 0.585;
      put(ids.ring[0], add(ic, [rr, 0, 0]), 0.35);
      put(ids.ring[1], add(ic, [0, -rr, 0]), 0.35);
      put(ids.ring[2], add(ic, [-rr, 0, 0]), 0.35);
      put(ids.ring[3], add(ic, [0, rr, 0]), 0.35);
      // Coins de l'œil, fixes sur la tête.
      put(ids.out, add(Eh, [side * 1.5, 0.10, -0.70]), 0.35);
      put(ids.inn, add(Eh, [-side * 1.4, 0.25, -0.85]), 0.35);
      // Paupières : elles accompagnent le regard vertical.
      const gy = g[1] * r;
      const upY = (-0.48 + 0.8 * gy) * (1 - closed) + 0.35 * closed;
      const loY = 0.42 + 0.3 * gy;
      [0, 0.5, -0.5].forEach((dx, j) => {
        put(ids.up[j], add(Eh, [dx, upY, -1.15]), 0.4);
        put(ids.lo[j], add(Eh, [dx, loY, -1.10]), 0.4);
      });
    };
    eye(-3.15, -1, { iris: LM.R_IRIS, ring: LM.R_RING, out: LM.R_OUT, inn: LM.R_IN, up: LM.R_UP, lo: LM.R_LO });
    eye(+3.15, +1, { iris: LM.L_IRIS, ring: LM.L_RING, out: LM.L_OUT, inn: LM.L_IN, up: LM.L_UP, lo: LM.L_LO });

    put(LM.SIDE_R, [-7.0, 1.5, 5.0], 0.7);
    put(LM.SIDE_L, [7.0, 1.5, 5.0], 0.7);
    put(LM.TOP, [0, -7.0, -0.3], 0.7);
    put(LM.CHIN, [0, 11.0, 0.5], 0.7);
    return lm;
  }
}
