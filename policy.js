// The submitted LoopedWSP policy, run in the browser from its own weights.
// data/policy_weights.json holds the 3,950 non-zero entries of the 667,506 numbers in lwsp/network/weights.npz.
// The arithmetic is lwsp/runner.py: embed, then the same block (13 attention heads, one ReLU MLP) 32 times.
// Shortcut: a key whose score is 59 or more below the best one gets a soft-max weight under 1e-25, which
// double precision cannot see, so those keys are skipped.
"use strict";
const GRID = 33, CENTER = 16, HEADINGS = 24, N = GRID * GRID + HEADINGS + 1;

function tokens(blocked, source, heading) {          // the ROUTE call of lwsp/tokenizer.py
  const t = [];
  for (let u = 0; u < GRID; u++) for (let v = 0; v < GRID; v++) {
    const i = u * GRID + v, edge = !u || !v || u === GRID - 1 || v === GRID - 1;
    const b = (edge || blocked[i]) && i !== CENTER * GRID + CENTER ? 1 : 0;
    t.push([0, u, v, b, source === i && !b ? 1 : 0, HEADINGS, 0, 0, 0, 0, HEADINGS]);
  }
  for (let k = 0; k < HEADINGS; k++) t.push([2, CENTER, CENTER, 0, 0, (heading + k) % HEADINGS, 0, 0, 0, 0, k]);
  t.push([1, CENTER, CENTER, 0, 0, heading, 5, 0, 0, 0, HEADINGS]);
  return t;
}

function load(json) {
  const rows = (name) => {                            // sparse rows: input channel -> [output channel, value]
    const { shape, i, v } = json.w[name], r = Array.from({ length: shape[0] }, () => []);
    i.forEach((x, n) => r[Math.floor(x / shape[1])].push([x % shape[1], v[n]]));
    return r;
  };
  const dense = (name) => { const { shape, i, v } = json.w[name], a = new Float64Array(shape[0]); i.forEach((x, n) => a[x] = v[n]); return a; };
  return { ...json, D: 245, emb: [...Array(11).keys()].map((f) => rows("emb." + f)),
    Wq: rows("L0.Wq"), Wk: rows("L0.Wk"), Wv: rows("L0.Wv"), Wo: rows("L0.Wo"), W1: rows("L0.W1"), W2: rows("L0.W2"),
    b1: dense("L0.b1"), b2: dense("L0.b2"), outW: rows("out.W"), outb: dense("out.b") };
}

const times = (h, n, d, W, m) => {                    // h (n x d) @ sparse W (d x m)
  const o = new Float64Array(n * m);
  for (let c = 0; c < d; c++) { const w = W[c]; if (!w.length) continue;
    for (let i = 0; i < n; i++) { const x = h[i * d + c]; if (x !== 0) for (const [j, y] of w) o[i * m + j] += x * y; } }
  return o;
};

function embed(net, t) {
  const h = new Float64Array(N * net.D);
  t.forEach((row, i) => row.forEach((x, f) => net.emb[f][x].forEach(([c, y]) => h[i * net.D + c] += y)));
  return h;
}

function pass(net, h, off) {                          // one pass of the shared block
  const { D, heads } = net, K = heads.reduce((a, x) => a + x[0], 0), V = heads.reduce((a, x) => a + x[1], 0);
  const q = times(h, N, D, net.Wq, K), k = times(h, N, D, net.Wk, K), v = times(h, N, D, net.Wv, V);
  const a = new Float64Array(N * V), score = new Float64Array(N), seen = new Int32Array(N).fill(-1);
  let k0 = 0, v0 = 0;
  heads.forEach(([dk, dv], head) => {
    if (!off.has(head)) {
      const keys = [], common = [];
      for (let c = 0; c < dk; c++) { const l = []; for (let j = 0; j < N; j++) { const x = k[j * K + k0 + c]; if (x) l.push(j, x); }
        keys.push(l); common.push(l.length > N); }
      const scale = 1 / Math.sqrt(dk), same = new Map(); // equal queries read equal values
      for (let i = 0; i < N; i++) {
        const hit = [], wide = []; let twin = "";
        for (let c = 0; c < dk; c++) { const x = q[i * K + k0 + c]; if (!x) continue;
          twin += c + ":" + x + " ";
          if (common[c]) { wide.push([c, x]); continue; }
          const l = keys[c]; for (let n = 0; n < l.length; n += 2) { const j = l[n];
            if (seen[j] !== i) { seen[j] = i; score[j] = 0; hit.push(j); } score[j] += x * l[n + 1] * scale; } }
        const out = i * V + v0;
        if (same.has(twin)) { a.copyWithin(out, same.get(twin), same.get(twin) + dv); continue; }
        const base = (j) => { let s = 0; for (const [c, x] of wide) s += x * k[j * K + k0 + c] * scale; return s; };
        let best = -Infinity; for (const j of hit) { score[j] += base(j); if (score[j] > best) best = score[j]; }
        let list = hit, rest = -Infinity;             // the best any untouched key could score
        for (const [c, x] of wide) rest = (rest === -Infinity ? 0 : rest) + Math.max(0, x) * scale;
        if (!wide.length) rest = 0;
        if (best - rest < 59) {                       // not decided by the touched keys alone: score every key
          list = []; for (let j = 0; j < N; j++) { if (seen[j] !== i) score[j] = base(j); if (score[j] > best) best = score[j]; list.push(j); }
        }
        let z = 0;
        for (const j of list) { const e = Math.exp(score[j] - best); if (e < 1e-25) continue; z += e;
          for (let c = 0; c < dv; c++) a[out + c] += e * v[j * V + v0 + c]; }
        for (let c = 0; c < dv; c++) a[out + c] /= z;
        same.set(twin, out);
      }
      seen.fill(-1);
    }
    k0 += dk; v0 += dv;
  });
  const back = times(a, N, V, net.Wo, D); for (let i = 0; i < h.length; i++) h[i] += back[i];
  const F = net.b1.length, m = times(h, N, D, net.W1, F);
  for (let i = 0; i < N; i++) for (let c = 0; c < F; c++) m[i * F + c] = Math.max(0, m[i * F + c] + net.b1[c]);
  const up = times(m, N, F, net.W2, D);
  for (let i = 0; i < N; i++) for (let c = 0; c < D; c++) h[i * D + c] += up[i * D + c] + net.b2[c];
}

function read(net, h) {                               // which cells the wave has reached, and the agent's read-out
  const { D } = net, wave = new Uint8Array(GRID * GRID), parent = new Int8Array(GRID * GRID).fill(-1), logits = Array.from(net.outb);
  for (let i = 0; i < GRID * GRID; i++) { wave[i] = h[i * D + net.reached] > 0.5 ? 1 : 0;
    for (let j = 0; j < 8; j++) if (h[i * D + net.dir[0] + j] > 0.5) parent[i] = j; }
  for (let c = 0; c < D; c++) for (const [j, y] of net.outW[c]) logits[j] += h[(N - 1) * D + c] * y;
  let best = 0; logits.forEach((x, j) => { if (x > logits[best]) best = j; });
  return { wave, parent, logits, action: net.alphabet[best] };
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  let net, job = 0;
  self.onmessage = async ({ data }) => {
    if (data.weights) { net = load(data.weights); self.postMessage({ ready: true }); return; }
    const id = ++job, h = embed(net, tokens(data.blocked, data.source, data.heading)), off = new Set(data.off);
    for (let p = 0; p <= 32; p++) {
      if (p) pass(net, h, off);
      self.postMessage({ id: data.id, pass: p, ...read(net, h) });
      await new Promise((r) => setTimeout(r));        // let a newer request in
      if (id !== job) return;
    }
  };
} else if (typeof module !== "undefined") module.exports = { load, tokens, embed, pass, read };
