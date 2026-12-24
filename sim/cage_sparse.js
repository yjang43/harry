// Sparse Cholesky for the cage ARAP global step (kim 2026-11-20, jason: "speed up the cage worker"; opt-in ?cage_sparse=1).
// The shipped cage.bin carries K + diag(anchor_w) as a banded Cholesky in RCM order: its envelope grows with the cage
// (A0 181k entries, the 6.1k-node "full limbs" cage 1.77M, 289 per row) and the two triangular solves per ARAP iteration
// were ~70% of a full-limbs solve. Here K is rebuilt from the cage's own tets / gradients / volumes / anchor weights
// (sum_t vol_t g_i . g_j + w_i; equals the band factor's L L^T to float32 precision; float32 structural zeros dropped), ordered
// by minimum degree (or opts.perm, e.g. tools/lab4d/cage_order.py's SuperLU order; opts.order "nd" = geometric nested dissection)
// and factored once at init (up-looking Cholesky, CSparse's cs_chol). Same system, so the solve matches the band solve to rounding.
// Fill (L nnz) / solve: A0 RCM band envelope 181k -> 70k; full limbs (6.1k nodes) 1.77M -> 456k. Init: 0.3 s / 2.3 s.
//   const S = sparseFactor(C); ... sparseSolve(S, rhs, out)   // rhs, out: N*3 interleaved (out may alias rhs)

// geometric nested dissection: split the node set at the median of its longest axis; the separator is the left-side nodes
// with a neighbour on the right; order = left, right, separator (recursively); small parts keep their input order
function ndOrder(N, nodes, adjP, adjI, leaf = 48, sepMin = true) {
  const order = new Int32Array(N); let pos = 0;
  const side = new Int8Array(N);                                  // scratch: 1 = left, 2 = right in the current split
  const rec = (ids) => {
    if (ids.length <= leaf) { for (const v of ids) order[pos++] = v; return; }
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const v of ids) for (let a = 0; a < 3; a++) { const x = nodes[v * 3 + a]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x; }
    let ax = 0; for (let a = 1; a < 3; a++) if (hi[a] - lo[a] > hi[ax] - lo[ax]) ax = a;
    const srt = Array.from(ids).sort((p, q) => nodes[p * 3 + ax] - nodes[q * 3 + ax] || p - q), h = srt.length >> 1;
    for (let k = 0; k < srt.length; k++) side[srt[k]] = k < h ? 1 : 2;
    // separator: the boundary nodes of one side (the smaller boundary, sepMin)
    const bnd = [[], []];
    for (const v of srt) { const o = side[v] === 1 ? 2 : 1; for (let p = adjP[v]; p < adjP[v + 1]; p++) if (side[adjI[p]] === o) { bnd[side[v] - 1].push(v); break; } }
    const sepSide = sepMin && bnd[1].length < bnd[0].length ? 2 : 1, inSep = new Set(bnd[sepSide - 1]);
    const L = [], R = [], Sp = [];
    for (const v of srt) { if (inSep.has(v)) Sp.push(v); else (side[v] === 1 ? L : R).push(v); }
    for (const v of srt) side[v] = 0;
    if (!L.length || !R.length) { for (const v of srt) order[pos++] = v; return; }
    rec(L); rec(R); for (const v of Sp) order[pos++] = v;
  };
  rec(Array.from({ length: N }, (_, i) => i));
  return order;
}

// minimum degree on the explicit elimination graph (exact external degree; ties by node index). Typed-array adjacency
// lists grown in place; a node's list may hold eliminated nodes, dropped lazily
function mdOrder(N, adjP, adjI) {
  const nb = Array.from({ length: N }, (_, i) => new Set(adjI.subarray(adjP[i], adjP[i + 1])));
  const deg = new Int32Array(N), done = new Uint8Array(N), order = new Int32Array(N);
  // bucket queue by degree
  const head = new Int32Array(N + 1).fill(-1), next = new Int32Array(N).fill(-1), prev = new Int32Array(N).fill(-1);
  const ins = (v) => { const d = deg[v]; next[v] = head[d]; prev[v] = -1; if (head[d] >= 0) prev[head[d]] = v; head[d] = v; };
  const del = (v) => { const d = deg[v]; if (prev[v] >= 0) next[prev[v]] = next[v]; else head[d] = next[v]; if (next[v] >= 0) prev[next[v]] = prev[v]; };
  for (let i = 0; i < N; i++) { deg[i] = nb[i].size; ins(i); }
  let md = 0;
  for (let k = 0; k < N; k++) {
    while (head[md] < 0) md++;
    const v = head[md]; del(v); done[v] = 1; order[k] = v;
    const L = Array.from(nb[v]);
    for (const u of L) { nb[u].delete(v); }
    for (const u of L) { const S = nb[u]; for (const w of L) if (w !== u) S.add(w); del(u); deg[u] = S.size; ins(u); if (deg[u] < md) md = deg[u]; }
    nb[v] = null;
  }
  return order;
}

export function sparseFactor(C, opts = {}) {
  const { N, T, tets, grad, vol, anchorW, nodes } = C;
  // node adjacency (pattern of K) and the K entries, CSR, float64
  const nb = Array.from({ length: N }, () => new Map());
  for (let t = 0; t < T; t++) for (let i = 0; i < 4; i++) {
    const a = tets[t * 4 + i], gi = t * 12 + i * 3;
    for (let j = 0; j < 4; j++) {
      const b = tets[t * 4 + j], gj = t * 12 + j * 3;
      const v = vol[t] * (grad[gi] * grad[gj] + grad[gi + 1] * grad[gj + 1] + grad[gi + 2] * grad[gj + 2]);
      nb[a].set(b, (nb[a].get(b) ?? 0) + v);
    }
  }
  for (let i = 0; i < N; i++) nb[i].set(i, (nb[i].get(i) ?? 0) + anchorW[i]);
  // drop the structural zeros: on these grid-like cages over half the tet-edge entries are g_i . g_j sums that cancel (right-angle
  // corners), left at ~1e-13 relative by the float32 gradients; kept, they triple the fill of a minimum-degree order (A0 114k -> 592k)
  const dropTol = opts.dropTol ?? 1e-9;
  for (let i = 0; i < N; i++) for (const [j, v] of nb[i]) if (j !== i && Math.abs(v) <= dropTol * Math.sqrt(nb[i].get(i) * nb[j].get(j))) nb[i].delete(j);
  const adjP = new Int32Array(N + 1); for (let i = 0; i < N; i++) adjP[i + 1] = adjP[i] + nb[i].size - 1;
  const adjI = new Int32Array(adjP[N]); for (let i = 0, p = 0; i < N; i++) for (const j of nb[i].keys()) if (j !== i) adjI[p++] = j;
  const tO = performance.now(), perm = opts.perm ?? (opts.order === "nd" ? ndOrder(N, nodes, adjP, adjI, opts.leaf ?? 16, opts.sepMin ?? true) : mdOrder(N, adjP, adjI)), orderMs = performance.now() - tO;        // perm[k] = original node of position k
  const pinv = new Int32Array(N); for (let k = 0; k < N; k++) pinv[perm[k]] = k;
  // permuted upper triangle by column: column k holds rows i <= k (CSparse's cs_chol reads A(0:k, k))
  const Ap = new Int32Array(N + 1);
  for (let k = 0; k < N; k++) { let c = 0; for (const j of nb[perm[k]].keys()) if (pinv[j] <= k) c++; Ap[k + 1] = Ap[k] + c; }
  const Ai = new Int32Array(Ap[N]), Ax = new Float64Array(Ap[N]);
  for (let k = 0; k < N; k++) { let p = Ap[k]; for (const [j, v] of nb[perm[k]]) if (pinv[j] <= k) { Ai[p] = pinv[j]; Ax[p++] = v; } }
  // elimination tree (cs_etree, symmetric: no ATA)
  const parent = new Int32Array(N).fill(-1), anc = new Int32Array(N).fill(-1);
  for (let k = 0; k < N; k++) for (let p = Ap[k]; p < Ap[k + 1]; p++) {
    for (let i = Ai[p]; i !== -1 && i < k; ) { const nx = anc[i]; anc[i] = k; if (nx === -1) { parent[i] = k; break; } i = nx; }
  }
  // row patterns via ereach: column counts, then the numeric up-looking factorisation
  const w = new Int32Array(N).fill(-1), s = new Int32Array(N);
  const ereach = (k) => {
    let top = N; w[k] = k;
    for (let p = Ap[k]; p < Ap[k + 1]; p++) {
      let i = Ai[p]; if (i > k) continue; let len = 0;
      for (; w[i] !== k; i = parent[i]) { s[len++] = i; w[i] = k; }
      while (len > 0) s[--top] = s[--len];
    }
    return top;
  };
  const cnt = new Int32Array(N).fill(1);                         // the diagonal
  for (let k = 0; k < N; k++) { const top = ereach(k); for (let q = top; q < N; q++) cnt[s[q]]++; }
  const Lp = new Int32Array(N + 1); for (let k = 0; k < N; k++) Lp[k + 1] = Lp[k] + cnt[k];
  const Li = new Int32Array(Lp[N]), Lx = new Float64Array(Lp[N]), c = Int32Array.from(Lp.subarray(0, N)), x = new Float64Array(N);
  w.fill(-1);
  for (let k = 0; k < N; k++) {
    const top = ereach(k);
    x[k] = 0; for (let p = Ap[k]; p < Ap[k + 1]; p++) if (Ai[p] <= k) x[Ai[p]] = Ax[p];
    let d = x[k]; x[k] = 0;
    for (let q = top; q < N; q++) {
      const i = s[q], lki = x[i] / Lx[Lp[i]]; x[i] = 0;
      for (let p = Lp[i] + 1; p < c[i]; p++) x[Li[p]] -= Lx[p] * lki;
      d -= lki * lki; const p = c[i]++; Li[p] = k; Lx[p] = lki;
    }
    if (!(d > 0)) throw new Error(`cage_sparse: not positive definite at ${k}`);
    const p = c[k]++; Li[p] = k; Lx[p] = Math.sqrt(d);
  }
  return { N, perm, pinv, Lp, Li, Lx, nnz: Lp[N], orderMs, y: new Float64Array(N * 3) };
}

// L L^T x = P rhs: forward (column-oriented, L in CSC with the diagonal first) and backward (L^T, the same columns)
export function sparseSolve(S, rhs, out) {
  const { N, perm, Lp, Li, Lx, y } = S;
  for (let k = 0; k < N; k++) { const o = perm[k] * 3; y[k * 3] = rhs[o]; y[k * 3 + 1] = rhs[o + 1]; y[k * 3 + 2] = rhs[o + 2]; }
  for (let j = 0; j < N; j++) {
    const p0 = Lp[j], d = Lx[p0], j3 = j * 3, a = (y[j3] /= d), b = (y[j3 + 1] /= d), cc = (y[j3 + 2] /= d);
    for (let p = p0 + 1, pe = Lp[j + 1]; p < pe; p++) { const l = Lx[p], i3 = Li[p] * 3; y[i3] -= l * a; y[i3 + 1] -= l * b; y[i3 + 2] -= l * cc; }
  }
  for (let j = N - 1; j >= 0; j--) {
    const p0 = Lp[j], j3 = j * 3; let a = y[j3], b = y[j3 + 1], cc = y[j3 + 2];
    for (let p = p0 + 1, pe = Lp[j + 1]; p < pe; p++) { const l = Lx[p], i3 = Li[p] * 3; a -= l * y[i3]; b -= l * y[i3 + 1]; cc -= l * y[i3 + 2]; }
    const d = Lx[p0]; y[j3] = a / d; y[j3 + 1] = b / d; y[j3 + 2] = cc / d;
  }
  for (let k = 0; k < N; k++) { const o = perm[k] * 3; out[o] = y[k * 3]; out[o + 1] = y[k * 3 + 1]; out[o + 2] = y[k * 3 + 2]; }
}
