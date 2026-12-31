// Three ways to a goal on one floor. rat: the goal map of human_rat_choices (site/js/sim.js, class Hippo, stage 8), its lattice widened from 10 x 10
// to this floor and nothing else changed: a value wave from the goal, a link closed at every bump, the goal's pull taken away where it has been.
// fly: a rule written for this page after his scanned fly: smell that ignores walls, five wall feelers, a memory of places already smelled.
"use strict";
(function (root) {
  const G = 33, N = G * G, GAM = .8, SIG = .75, ETA = .25, id = (u, v) => u * G + v, M4 = [[1, 0], [-1, 0], [0, 1], [0, -1]], M8 = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const inside = (u, v) => u >= 0 && v >= 0 && u < G && v < G, wall = (map, u, v) => !inside(u, v) || !u || !v || u === G - 1 || v === G - 1 || !!map[id(u, v)];
  const next = (s, a) => { const u = (s / G | 0) + M4[a][0], v = s % G + M4[a][1]; return inside(u, v) ? id(u, v) : s; };
  const NX = Int32Array.from({ length: N * 4 }, (_, q) => next(q >> 2, q & 3));
  const kern = (c, x) => Math.exp(-(((x / G | 0) - (c / G | 0)) ** 2 + (x % G - c % G) ** 2) / (2 * SIG * SIG));
  function value(open, Ge) { const v = Float64Array.from(Ge); let list = [...Ge.keys()].filter((i) => Ge[i] > 1e-12);                       // the same fixed point as sweeping the whole lattice
    while (list.length) { const nx = new Set(); for (const s of list) for (let a = 0; a < 4; a++) { const n = NX[s * 4 + a], b = a ^ 1; if (n !== s && open[n * 4 + b] && GAM * v[s] > v[n] * (1 + 1e-12)) { v[n] = GAM * v[s]; nx.add(n); } } list = [...nx]; } return v; }
  function rat(map, start, goal, cap = 600) {
    const open = new Uint8Array(N * 4).fill(1), Ge = Float64Array.from({ length: N }, (_, x) => ETA * kern(goal, x)); let v = value(open, Ge), s = start, last = -1; const log = [{ s, bump: 0, v }];
    for (let k = 0; k < cap && s !== goal; k++) { let a = -1, best = -1; for (const q of [last, 0, 1, 2, 3]) { if (q < 0) continue; const x = open[s * 4 + q] ? v[NX[s * 4 + q]] : -1; if (x > best * (1 + 1e-9)) { best = x; a = q; } } if (a < 0 || best <= 0) break;
      const n = NX[s * 4 + a], hit = wall(map, n / G | 0, n % G); if (hit) { open[s * 4 + a] = 0; } else { s = n; last = a; if (s !== goal) for (let x = 0; x < N; x++) if (Ge[x] > 1e-9) Ge[x] *= 1 - kern(s, x); }
      v = value(open, Ge); log.push({ s, bump: hit ? n + 1 : 0, v }); } return { log, ok: s === goal }; }
  function fly(map, start, goal, cap = 600) {
    const gu = goal / G | 0, gv = goal % G, smell = (u, v) => -Math.hypot(u - gu, v - gv), seen = new Float32Array(N); let u = start / G | 0, v = start % G, h = 0, b = -1e9; M8.forEach((m, i) => { const q = smell(u + m[0], v + m[1]) / 1; if (q > b) { b = q; h = i; } });
    const log = [{ s: start, bump: 0, feel: 0, h }];
    for (let k = 0; k < cap && id(u, v) !== goal; k++) { seen[id(u, v)]++; let pick = -1, best = -1e9, feel = 0; for (let r = -2; r <= 2; r++) { const d = (h + r + 8) % 8, m = M8[d], x = u + m[0], y = v + m[1], shut = wall(map, x, y) || (m[0] && m[1] && wall(map, x, v) && wall(map, u, y)); if (shut) { feel |= 1 << (r + 2); continue; } const q = smell(x, y) - 1.6 * seen[id(x, y)] - .15 * Math.abs(r); if (q > best) { best = q; pick = d; } }
      if (pick < 0) { h = (h + 4) % 8; log.push({ s: id(u, v), bump: 0, feel, h }); continue; } h = pick; u += M8[h][0]; v += M8[h][1]; log.push({ s: id(u, v), bump: 0, feel, h }); } return { log, ok: id(u, v) === goal }; }
  function follow(frame, start, goal) { const log = [{ s: start, bump: 0 }]; let s = start; for (let k = 0; k < 90 && s !== goal; k++) { const d = frame.parent[s]; if (d < 0) break; s += M8[d][0] * G + M8[d][1]; log.push({ s, bump: 0 }); } return { log, ok: s === goal }; }
  root.Minds = { G, rat, fly, follow, wall };
})(typeof module !== "undefined" ? module.exports : window);
