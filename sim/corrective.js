// Pose-space corrective for the cage (kim, E7 / r2_v7): per-frame REST offsets predicted from the bone matrices, the same
// predictor as tools/lab4d/corrective_offsets.py (model from corrective_fit.py, packed by corrective_web.py):
//   q_j = vec(R_j - I), R_j the LOCAL rotation of joint j (R_parent^T R_j from the skin matrices; rest rotations are identity)
//   r_n = [q_top1 q_top2 q_top3 1] W_n                    (per-node ridge on its top-3 skinning joints)
//   fade_n from the mean distance to the knn nearest training features (1 below thr_n, 0 at ramp x thr_n); |r_n| <= rmax_n
//   2 Jacobi smoothing passes on the cage graph; rigid (zero-mask) nodes stay 0; then the degenerate-tet guard (halve the
//   nodes of tets whose corrected rest has det <= 0 or sigma outside [lo, hi], taper the scale over the graph, <= 12 rounds).
// Used by cage_worker.js (opt-in: init carries corr). No per-frame allocations.

export function parseCorr(buf) {
  const h = new Int32Array(buf, 0, 8); if (h[0] !== 0x434F5252) throw new Error("corrective.bin: bad magic");
  const [, , N, J, R, knn, smooth, nnb] = h; let o = 32;
  const take = (C, n) => { const a = new C(buf.slice(o, o + n * C.BYTES_PER_ELEMENT)); o += n * C.BYTES_PER_ELEMENT; return a; };
  const fl = take(Float32Array, 3);
  return { N, J, R, knn, smooth, ramp: fl[0], lo: fl[1], hi: fl[2], parents: take(Int32Array, J), top3: take(Int32Array, N * 3), zero: take(Int32Array, N),
    nbOff: take(Int32Array, N + 1), nbIdx: take(Int32Array, nnb), W: take(Float32Array, N * 84), rmax: take(Float32Array, N), thr: take(Float32Array, N),
    ref: take(Float32Array, R * (J - 1) * 9) };
}

export class Corrective {
  constructor(M, cage) {
    this.M = M; this.C = cage; const { N, J, R } = M;
    if (N !== cage.N) throw new Error(`corrective: ${N} nodes != cage ${cage.N}`);
    this.q = new Float64Array((J - 1) * 9); this.D = new Float64Array(J * R); this.r = new Float64Array(N * 3); this.r2 = new Float64Array(N * 3);
    this.sc = new Float64Array(N); this.sc2 = new Float64Array(N); this.mark = new Uint8Array(N); this.best = new Float64Array(M.knn);
    // the kNN fade depends only on the node's top-3 joint triple: compute it once per distinct triple
    const key = new Map(); this.tri = new Int32Array(N);
    for (let n = 0; n < N; n++) { const k = M.top3[n * 3] + "," + M.top3[n * 3 + 1] + "," + M.top3[n * 3 + 2]; if (!key.has(k)) key.set(k, key.size); this.tri[n] = key.get(k); }
    this.triJ = new Int32Array(key.size * 3); for (let n = 0; n < N; n++) this.triJ.set(M.top3.subarray(n * 3, n * 3 + 3), this.tri[n] * 3);
    this.triD = new Float64Array(key.size);
    this.out = new Float32Array(N * 3); this.fadeMean = 0; this.guardRounds = 0; this.f9 = new Float64Array(9);
  }
  // B: bone skin matrices (J*12, 3x3 column-major then t) -> this.out (N*3 rest-space offsets, float32)
  predict(B) {
    const { N, J, R, knn, parents, top3, W, rmax, thr, ref, ramp, zero, nbOff, nbIdx } = this.M, q = this.q, D = this.D, r = this.r;
    for (let j = 1; j < J; j++) {                                    // local R_j = G_p^T G_j (G[a][b] = B[o + 3b + a])
      const o = j * 12, p = parents[j] * 12, qo = (j - 1) * 9;
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
        const v = B[p + a * 3] * B[o + b * 3] + B[p + a * 3 + 1] * B[o + b * 3 + 1] + B[p + a * 3 + 2] * B[o + b * 3 + 2];
        q[qo + a * 3 + b] = v - (a === b ? 1 : 0);
      }
    }
    for (let j = 1; j < J; j++) {                                    // squared distance of joint j's features to each ref frame
      const qo = (j - 1) * 9;
      for (let k = 0; k < R; k++) {
        const ro = (k * (J - 1) + j - 1) * 9; let s = 0;
        for (let i = 0; i < 9; i++) { const d = q[qo + i] - ref[ro + i]; s += d * d; }
        D[j * R + k] = s;
      }
    }
    const best = this.best, tri = this.tri, triJ = this.triJ, triD = this.triD; let fsum = 0;
    for (let u = 0; u < triD.length; u++) {                         // mean distance to the knn nearest training features
      const j1 = triJ[u * 3], j2 = triJ[u * 3 + 1], j3 = triJ[u * 3 + 2];
      best.fill(Infinity);
      for (let k = 0; k < R; k++) {
        const d = D[j1 * R + k] + D[j2 * R + k] + D[j3 * R + k];
        if (d < best[knn - 1]) { let i = knn - 1; while (i > 0 && best[i - 1] > d) { best[i] = best[i - 1]; i--; } best[i] = d; }
      }
      let dm = 0; for (let i = 0; i < knn; i++) dm += Math.sqrt(best[i]); triD[u] = dm / knn;
    }
    for (let n = 0; n < N; n++) {
      if (zero[n]) { r[n * 3] = r[n * 3 + 1] = r[n * 3 + 2] = 0; continue; }
      let x = 0, y = 0, z = 0; const w = n * 84;
      for (let s = 0; s < 3; s++) {
        const qo = (top3[n * 3 + s] - 1) * 9;
        for (let i = 0; i < 9; i++) { const v = q[qo + i], o = w + (s * 9 + i) * 3; x += v * W[o]; y += v * W[o + 1]; z += v * W[o + 2]; }
      }
      x += W[w + 81]; y += W[w + 82]; z += W[w + 83];
      const dm = triD[tri[n]];
      const fade = Math.min(1, Math.max(0, (ramp - dm / thr[n]) / (ramp - 1))); fsum += fade;
      const m = Math.sqrt(x * x + y * y + z * z), c = Math.min(1, rmax[n] / (m + 1e-12)) * fade;
      r[n * 3] = x * c; r[n * 3 + 1] = y * c; r[n * 3 + 2] = z * c;
    }
    this.fadeMean = fsum / N;
    for (let s = 0; s < this.M.smooth; s++) {                        // Jacobi: r = 0.5 r + 0.5 mean(r[nb]); rigid stay 0
      const r2 = this.r2;
      for (let n = 0; n < N; n++) {
        const a = nbOff[n], b = nbOff[n + 1];
        for (let c = 0; c < 3; c++) {
          let m = r[n * 3 + c]; if (b > a) { m = 0; for (let i = a; i < b; i++) m += r[nbIdx[i] * 3 + c]; m /= b - a; }
          r2[n * 3 + c] = zero[n] ? 0 : 0.5 * r[n * 3 + c] + 0.5 * m;
        }
      }
      r.set(r2);
    }
    if (this.gain) for (let n = 0; n < N; n++) { const g = this.gain[n]; r[n * 3] *= g; r[n * 3 + 1] *= g; r[n * 3 + 2] *= g; }
    if (this.rg) this.rg.project(r, true);                            // before the guard, so it checks the final offsets (tim)
    this.guard();
    const out = this.out, sc = this.sc; for (let n = 0; n < N; n++) for (let c = 0; c < 3; c++) out[n * 3 + c] = r[n * 3 + c] * sc[n];
    return out;
  }
  // opt-in per-region gain (jason / damian 2026-11-19; ?corr_g_ears=&corr_g_face=, default 1 = unchanged): the predicted offset of
  // node n is scaled by 1 + (gEars - 1) e_n + (gFace - 1) f_n, e_n / f_n = the node's skinning-weight share on the ear joints /
  // on the face joints (head, jaw, eyes, lids), so it ramps across the neck; applied after the smoothing, before the guard.
  // Callers clamp the gains to [0, 1] (main.js, runtime_frames.py): above 1 the offset could exceed the rmax cap applied earlier
  setGains(gEars, gFace, earJ, faceJ) {
    if (gEars === 1 && gFace === 1) { this.gain = null; return; }
    const { N, nodeJoints, nodeWeights } = this.C, E = new Set(earJ), F = new Set(faceJ); this.gain = new Float32Array(N);
    for (let n = 0; n < N; n++) {
      let e = 0, f = 0, w = 0;
      for (let k = 0; k < 4; k++) { const j = nodeJoints[n * 4 + k], v = nodeWeights[n * 4 + k]; w += v; if (E.has(j)) e += v; else if (F.has(j)) f += v; }
      w = w || 1; this.gain[n] = 1 + (gEars - 1) * e / w + (gFace - 1) * f / w;
    }
  }
  // opt-in face-rigid projection (damian / jason 2026-11-19; ?corr_rigid_head=1, off by default): the face group's offsets
  // (RigidGroup; zero-mask nodes excluded, they keep 0) are replaced by their best-fit rigid motion after the gain, before the
  // guard, so only the non-rigid part of the face offset is dropped and the guard sees the final offsets
  setRigid(joints) { this.rg = new RigidGroup(this.C, joints, this.M.zero); if (this.rg.m < 4) this.rg = null; return this.rg ? this.rg.m : 0; }
  guard() {   // incremental: after the first full sweep only tets touching a node whose scale changed are re-checked (same result)
    const { N, T, tets, grad, nodes } = this.C, { lo, hi, nbOff, nbIdx } = this.M, r = this.r, sc = this.sc, sc2 = this.sc2, mark = this.mark, f = this.f9;
    if (!this.ntOff) {                                               // node -> tets (CSR), per-tet bad flag, scale snapshot
      const cnt = new Int32Array(N + 1); for (let i = 0; i < T * 4; i++) cnt[tets[i] + 1]++;
      for (let n = 0; n < N; n++) cnt[n + 1] += cnt[n];
      const idx = new Int32Array(T * 4), pos = cnt.slice(0, N); for (let t = 0; t < T; t++) for (let i = 0; i < 4; i++) idx[pos[tets[t * 4 + i]]++] = t;
      this.ntOff = cnt; this.ntIdx = idx; this.bad = new Uint8Array(T); this.tmark = new Uint8Array(T); this.scPrev = new Float64Array(N);
    }
    const bad = this.bad, tmark = this.tmark, ntOff = this.ntOff, ntIdx = this.ntIdx, scPrev = this.scPrev;
    // exact skip (Weyl): the rest F of every tet is I (sigma 1), and |sigma_k(I + dF) - 1| <= |dF|_2 <= sum_i |r_i| sc_i |g_i|,
    // so a tet whose bound is below min(1 - lo, hi - 1) cannot be bad (det > 0 too): no F / eigen solve for it
    if (!this.gn) { this.gn = new Float64Array(T * 4); for (let i = 0; i < T * 4; i++) this.gn[i] = Math.hypot(grad[i * 3], grad[i * 3 + 1], grad[i * 3 + 2]); this.rn = new Float64Array(N); }
    const gn = this.gn, rn = this.rn, thr = Math.min(1 - lo, hi - 1) - 1e-4;
    for (let n = 0; n < N; n++) rn[n] = Math.hypot(r[n * 3], r[n * 3 + 1], r[n * 3 + 2]);
    let skipped = 0, checked = 0;
    const check = (t) => {
      let bnd = 0; for (let i = 0; i < 4; i++) { const n = tets[t * 4 + i]; bnd += rn[n] * sc[n] * gn[t * 4 + i]; }
      if (bnd < thr) { skipped++; return 0; }
      checked++; let f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0;
      for (let i = 0; i < 4; i++) {                                // F = sum_i x_i g_i^T (row-major), unrolled
        const n = tets[t * 4 + i], o = n * 3, g = t * 12 + i * 3, s = sc[n];
        const x = nodes[o] + r[o] * s, y = nodes[o + 1] + r[o + 1] * s, z = nodes[o + 2] + r[o + 2] * s, g0 = grad[g], g1 = grad[g + 1], g2 = grad[g + 2];
        f0 += x * g0; f1 += x * g1; f2 += x * g2; f3 += y * g0; f4 += y * g1; f5 += y * g2; f6 += z * g0; f7 += z * g1; f8 += z * g2;
      }
      return badF(f0, f1, f2, f3, f4, f5, f6, f7, f8, lo, hi) ? 1 : 0;
    };
    sc.fill(1); this.guardRounds = 0; let nbad = 0;
    for (let t = 0; t < T; t++) { bad[t] = check(t); nbad += bad[t]; }
    for (let it = 0; it < 12 && nbad; it++) {
      this.guardRounds++; scPrev.set(sc); mark.fill(0);
      for (let t = 0; t < T; t++) if (bad[t]) for (let i = 0; i < 4; i++) mark[tets[t * 4 + i]] = 1;
      for (let n = 0; n < N; n++) if (mark[n]) sc[n] *= 0.5;
      for (let p = 0; p < 2; p++) {                                  // taper: sc = min(sc, 0.5 sc + 0.5 mean(sc[nb]))
        for (let n = 0; n < N; n++) {
          const a = nbOff[n], b = nbOff[n + 1]; let m = 0; for (let i = a; i < b; i++) m += sc[nbIdx[i]];
          sc2[n] = b > a ? Math.min(sc[n], 0.5 * sc[n] + 0.5 * m / (b - a)) : sc[n];
        }
        sc.set(sc2);
      }
      if (it === 11) break;                                          // (the full version re-checks only to decide another round)
      tmark.fill(0);
      for (let n = 0; n < N; n++) if (sc[n] !== scPrev[n]) for (let i = ntOff[n]; i < ntOff[n + 1]; i++) tmark[ntIdx[i]] = 1;
      for (let t = 0; t < T; t++) if (tmark[t]) { const b = check(t); nbad += b - bad[t]; bad[t] = b; }
    }
    this.skipped = skipped; this.checked = checked;
  }

}

// Face group for the rigid projection (?corr_rigid_head=1): cage nodes whose DOMINANT skinning joint is in `joints` (main.js
// passes head, jaw, eye_l/r, lid_l/r), minus `skip` nodes. project(Q, isOffset): Kabsch fit of the rest nodes p (C.nodes) to the group's current
// positions q (isOffset: q = p + Q, else q = Q), R = polar factor of sum (q - qc)(p - pc)^T, t = qc - R pc; writes R p + t back
// (minus p when isOffset). Used on the corrective's offsets (Corrective.setRigid). No per-call allocations.
export class RigidGroup {
  constructor(C, joints, skip = null) {                               // skip: Int32Array(N), nonzero = leave out (zero-mask nodes)
    const { N, nodeJoints, nodeWeights, nodes } = C, js = new Set(joints), idx = [];
    for (let n = 0; n < N; n++) { if (skip && skip[n]) continue; let b = 0; for (let k = 1; k < 4; k++) if (nodeWeights[n * 4 + k] > nodeWeights[n * 4 + b]) b = k; if (js.has(nodeJoints[n * 4 + b])) idx.push(n); }
    this.nodes = nodes; this.g = Int32Array.from(idx); this.m = idx.length; this.pc = new Float64Array(3); this.M = new Float64Array(9); this.X = new Float64Array(9);
    for (const n of idx) for (let c = 0; c < 3; c++) this.pc[c] += nodes[n * 3 + c] / Math.max(1, idx.length);
  }
  project(Q, isOffset) {
    const nodes = this.nodes, g = this.g, pc = this.pc, M = this.M, X = this.X, m = this.m, w = isOffset ? 1 : 0; let qx = 0, qy = 0, qz = 0;
    for (let i = 0; i < m; i++) { const o = g[i] * 3; qx += w * nodes[o] + Q[o]; qy += w * nodes[o + 1] + Q[o + 1]; qz += w * nodes[o + 2] + Q[o + 2]; }
    qx /= m; qy /= m; qz /= m; M.fill(0);
    for (let i = 0; i < m; i++) {                                    // M = sum (q - qc)(p - pc)^T, row-major
      const o = g[i] * 3, px = nodes[o] - pc[0], py = nodes[o + 1] - pc[1], pz = nodes[o + 2] - pc[2];
      const ax = w * nodes[o] + Q[o] - qx, ay = w * nodes[o + 1] + Q[o + 1] - qy, az = w * nodes[o + 2] + Q[o + 2] - qz;
      M[0] += ax * px; M[1] += ax * py; M[2] += ax * pz; M[3] += ay * px; M[4] += ay * py; M[5] += ay * pz; M[6] += az * px; M[7] += az * py; M[8] += az * pz;
    }
    polar(M, X);
    const tx = qx - (X[0] * pc[0] + X[1] * pc[1] + X[2] * pc[2]), ty = qy - (X[3] * pc[0] + X[4] * pc[1] + X[5] * pc[2]), tz = qz - (X[6] * pc[0] + X[7] * pc[1] + X[8] * pc[2]);
    for (let i = 0; i < m; i++) {
      const o = g[i] * 3, x = nodes[o], y = nodes[o + 1], z = nodes[o + 2];
      Q[o] = X[0] * x + X[1] * y + X[2] * z + tx - w * x; Q[o + 1] = X[3] * x + X[4] * y + X[5] * z + ty - w * y; Q[o + 2] = X[6] * x + X[7] * y + X[8] * z + tz - w * z;
    }
  }
}

// orthogonal polar factor of a 3x3 (row-major) M into X: scaled Higham iteration X <- 0.5 (g X + X^-T / g), g = |det X|^(-1/3).
// M here is ~ the rest covariance of a 3-D node blob times a near-identity rotation: well conditioned, det > 0 (a reflection
// cannot arise from it); 2-3 iterations already reach 1e-9, 12 are run for margin (still microseconds).
function polar(M, X) {
  X.set(M); const s = Math.cbrt(Math.abs(det3(X))) || 1; for (let i = 0; i < 9; i++) X[i] /= s;
  for (let it = 0; it < 12; it++) {
    const a = X[0], b = X[1], c = X[2], d = X[3], e = X[4], f = X[5], g = X[6], h = X[7], k = X[8], D = det3(X); if (!(Math.abs(D) > 1e-12)) return;
    const gm = Math.pow(Math.abs(D), -1 / 3), iD = 1 / (D * gm);
    // X^-T = cofactor(X) / det
    X[0] = 0.5 * (gm * a + (e * k - f * h) * iD); X[1] = 0.5 * (gm * b + (f * g - d * k) * iD); X[2] = 0.5 * (gm * c + (d * h - e * g) * iD);
    X[3] = 0.5 * (gm * d + (c * h - b * k) * iD); X[4] = 0.5 * (gm * e + (a * k - c * g) * iD); X[5] = 0.5 * (gm * f + (b * g - a * h) * iD);
    X[6] = 0.5 * (gm * g + (b * f - c * e) * iD); X[7] = 0.5 * (gm * h + (c * d - a * f) * iD); X[8] = 0.5 * (gm * k + (a * e - b * d) * iD);
  }
}
function det3(X) { return X[0] * (X[4] * X[8] - X[5] * X[7]) - X[1] * (X[3] * X[8] - X[5] * X[6]) + X[2] * (X[3] * X[7] - X[4] * X[6]); }

// det(F) <= 0, or a singular value outside [lo, hi]. sigma_min >= lo <=> F^T F - lo^2 I is positive semidefinite, sigma_max <= hi
// <=> hi^2 I - F^T F is: Sylvester's leading minors of the shifted M (no eigen solve, no trig; strict "<" at the boundary like the SVD test)
function badF(a, b, c, d, e, g, h, k, l, lo, hi) {
  const det = a * (e * l - g * k) - b * (d * l - g * h) + c * (d * k - e * h);
  if (det <= 0) return true;
  const m00 = a * a + d * d + h * h, m11 = b * b + e * e + k * k, m22 = c * c + g * g + l * l;
  const m01 = a * b + d * e + h * k, m02 = a * c + d * g + h * l, m12 = b * c + e * g + k * l;
  return !posDef(m00 - lo * lo, m11 - lo * lo, m22 - lo * lo, m01, m02, m12) || !posDef(hi * hi - m00, hi * hi - m11, hi * hi - m22, -m01, -m02, -m12);
}
function posDef(a, b, c, x, y, z) {      // [[a x y] [x b z] [y z c]] positive definite (leading minors > 0)
  if (a <= 0) return false; const m2 = a * b - x * x; if (m2 <= 0) return false;
  return a * (b * c - z * z) - x * (x * c - z * y) + y * (x * z - b * y) > 0;
}
