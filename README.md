# spirit123.github.io

Bac à sable : petites pages d'essai servies en https par GitHub Pages.

- `regard/` — test de suivi du regard avec la caméra selfie : repères du visage par MediaPipe Face Landmarker, calibration en 13 points puis sur un point mobile, régression ridge. L'image est analysée sur l'appareil et n'en sort pas.
  - `gaze-core.js` : le calcul, sans DOM. `app.js` : caméra, calibration, affichage. `sim.js` : visage simulé pour les tests (`regard/?sim`).
- `tests/core.test.mjs` — tests du calcul sur le visage simulé : `node tests/core.test.mjs`.
- `tests/replay.mjs` — rejoue un fichier de mesures exporté par la page dans le même code : `node tests/replay.mjs mesures.json`.
