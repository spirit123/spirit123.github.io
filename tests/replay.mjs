// Rejoue un fichier de mesures réel dans le code de la page (gaze-core.js) : calibration, précision par axe, grille, distance.
// Usage : node tests/replay.mjs <mesures.json> [...]
import { readFileSync } from 'node:fs';
import { calibrate, suggestGrid, distanceCm, median } from '../regard/gaze-core.js';
for (const path of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(path, 'utf8'));
  const li = Object.fromEntries(d.landmarkIndex.map((k, i) => [k, i]));
  const [W, H] = d.meta.frame;
  const samples = [], dists = [];
  const first = new Map();
  for (const r of d.frames) {
    if (r[1] !== 0) continue;
    if (!first.has(r[2])) first.set(r[2], r[0]);
    // version 1 : l'image du changement de cible était mal étiquetée ; on écarte le tout début de chaque cible
    if (r[5] !== 1 || !r[7] || (d.version < 2 && r[0] - first.get(r[2]) < 900)) continue;
    samples.push({ f: Float64Array.from(r[7], (v) => v / 1000), x: r[3], y: r[4], g: r[2] });
    const P = (k) => [r[8][3 * li[k]] / 1e4 * W, r[8][3 * li[k] + 1] / 1e4 * H];
    const dd = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    dists.push(distanceCm((dd(P(469), P(471)) + dd(P(474), P(476))) / 2, W, H));
  }
  const res = calibrate(samples);
  const k = 0.0185, barH = 67;
  const g = suggestGrid(res.cvErrX, res.cvErrY, d.meta.vw, d.meta.vh - barH);
  console.log(`${path.split('/').slice(-2, -1)[0]} : ${samples.length} images · modèle « ${res.setName} » λ ${res.lambda} · erreur ${res.cvErr.toFixed(0)} px ≈ ${(res.cvErr * k).toFixed(1)} cm · largeur ${res.cvErrX.toFixed(0)} px ≈ ${(res.cvErrX * k).toFixed(1)} cm · hauteur ${res.cvErrY.toFixed(0)} px ≈ ${(res.cvErrY * k).toFixed(1)} cm · tremblement ${res.jitter.toFixed(0)} px · distance ≈ ${median(dists).toFixed(0)} cm · grille conseillée ${g.cols} × ${g.rows} · (page d'origine : ${d.calibration.cvErrPx.toFixed(0)} px)`);
}
