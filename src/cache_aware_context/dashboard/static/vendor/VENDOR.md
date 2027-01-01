# Vendored: three.js r160 (UMD `build/three.min.js`), MIT — see `LICENSE.three.txt`

Source: https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js (downloaded once, served from `/vendor/three.min.js` so the HUD is 100% offline).
Only change: the leading `console.warn(...)` deprecation notice of the UMD build was removed; everything else is byte-identical to the published r160 file.
Upgrade policy: replace the file + license together, re-run `tests/test_dashboard_v4.py` and the browser smoke.
