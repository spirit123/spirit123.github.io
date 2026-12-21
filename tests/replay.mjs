// Rejoue un fichier de mesures réel dans le code de la page (gaze-core.js) : calibration, précision par axe, grille, distance.
// La calibration est faite deux fois : sur les points seuls (comme la page jusqu'à la v14), puis avec le point mobile.
// Usage : node tests/replay.mjs <mesures.json> [...]
import { readFileSync } from 'node:fs';
import { calibrate, suggestGrid, distanceCm, median, withProducts, PURSUIT_LAG } from '../regard/gaze-core.js';

/** Les images d'un fichier de mesures, telles que la page les donne à calibrate(). */
export function samplesOf(d) {
  const li = Object.fromEntries(d.landmarkIndex.map((k, i) => [k, i]));
  const [W, H] = d.meta.frame;
  const samples = [], pursuit = [], dists = [], control = [], wiggle = [];
  const first = new Map();
  const p = d.pursuit, w = p && p.dur ? 2 * Math.PI / (p.dur / 1000) : 0;
  for (const r of d.frames) {
    if (!r[7]) continue;
    const f = withProducts(Float64Array.from(r[7].slice(0, 14), (v) => v / 1000));
    if (r[1] === 1 && r[6] === 1 && w && r[0] > p.t0_ms + 600 && r[0] < p.t0_ms + p.dur - 100) {
      // Point mobile : la cible est l'endroit où était le point PURSUIT_LAG ms plus tôt.
      const s = Math.min(Math.max(r[0] - PURSUIT_LAG - p.t0_ms, 0), p.dur) / 1000;
      pursuit.push({ f, x: p.cx + p.ax * Math.sin(3 * w * s), y: p.cy + p.ay * Math.sin(2 * w * s) });
    }
    // Contrôle (format 4) : les images retenues, comme pour les points. Tête : le regard reste au centre.
    if (r[1] === 3 && r[5] === 1 && r[6] === 1) control.push({ f, x: r[3], y: r[4], g: r[2] });
    if (r[1] === 2 && r[6] === 1 && d.wiggle && r[0] > d.wiggle.t0_ms + 300) wiggle.push({ f, x: r[3], y: r[4] });
    if (r[1] !== 0) continue;
    if (!first.has(r[2])) first.set(r[2], r[0]);
    // version 1 : l'image du changement de cible était mal étiquetée ; on écarte le tout début de chaque cible
    if (r[5] !== 1 || (d.version < 2 && r[0] - first.get(r[2]) < 900)) continue;
    samples.push({ f, x: r[3], y: r[4], g: r[2] });
    const P = (k) => [r[8][3 * li[k]] / 1e4 * W, r[8][3 * li[k] + 1] / 1e4 * H];
    const dd = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    dists.push(distanceCm((dd(P(469), P(471)) + dd(P(474), P(476))) / 2, W, H));
  }
  return { samples, pursuit, dists, control, wiggle };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const tot = [0, 0, 0];
  for (const path of process.argv.slice(2)) {
    const d = JSON.parse(readFileSync(path, 'utf8'));
    const { samples, pursuit, dists } = samplesOf(d);
    const old = calibrate(samples), res = calibrate(samples, { pursuit });
    const k = 0.0185, barH = 67;
    const g = suggestGrid(res.cvErrX, res.cvErrY, d.meta.vw, d.meta.vh - barH);
    const name = path.split('/').slice(-2, -1)[0];
    const orig = d.calibration ? `${d.calibration.cvErrPx.toFixed(0)} px` : '—';
    console.log(`${name} : ${samples.length} images de points · points seuls « ${old.setName} » λ ${old.lambda} : ${old.cvErr.toFixed(0)} px (page d'origine : ${orig})`
      + (res.pursuit ? ` | + ${res.pursuit.n} images du point mobile, ${res.pursuit.used ? 'utilisé' : 'écarté'} : « ${res.setName} » λ ${res.lambda} : ${res.cvErr.toFixed(0)} px ≈ ${(res.cvErr * k).toFixed(1)} cm · largeur ${res.cvErrX.toFixed(0)} · hauteur ${res.cvErrY.toFixed(0)} · tremblement ${res.jitter.toFixed(0)} px · grille ${g.cols} × ${g.rows}` : ' | pas de point mobile')
      + ` · distance ≈ ${median(dists).toFixed(0)} cm`);
    if (res.pursuit) { tot[0] += old.cvErr; tot[1] += res.cvErr; tot[2]++; }
  }
  if (tot[2] > 1) console.log(`moyenne sur ${tot[2]} séances avec point mobile : ${(tot[0] / tot[2]).toFixed(0)} px → ${(tot[1] / tot[2]).toFixed(0)} px`);
}
