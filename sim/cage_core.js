// Cage math shared by the main thread (every frame) and the ARAP worker (cage.js / cage_worker.js). No allocations.

// node LBS: X = sum_k w_k (M_j x_rest + t_j), bone mats B (J*12: 3x3 column-major then t)
// C.dq (tim 2026-11-19, v8, opt-in ?cage_dq=1 / cat.json cage.dq): dual-quaternion blend of the bone maps instead of linear
// (linear blending collapses volume at bent joints; with limb anchors that collapse tore the forearm)
const _dq = { q: null };
function boneDQ(B, nb) {
  if (!_dq.q || _dq.q.length < nb * 8) _dq.q = new Float64Array(nb * 8);
  const Q = _dq.q;
  for (let j = 0; j < nb; j++) {
    const o = j * 12, m00 = B[o], m10 = B[o + 1], m20 = B[o + 2], m01 = B[o + 3], m11 = B[o + 4], m21 = B[o + 5], m02 = B[o + 6], m12 = B[o + 7], m22 = B[o + 8];
    const tr = m00 + m11 + m22; let w, x, y, z;
    if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = 0.25 * s; x = (m21 - m12) / s; y = (m02 - m20) / s; z = (m10 - m01) / s; }
    else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; w = (m21 - m12) / s; x = 0.25 * s; y = (m01 + m10) / s; z = (m02 + m20) / s; }
    else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; w = (m02 - m20) / s; x = (m01 + m10) / s; y = 0.25 * s; z = (m12 + m21) / s; }
    else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; w = (m10 - m01) / s; x = (m02 + m20) / s; y = (m12 + m21) / s; z = 0.25 * s; }
    const n = 1 / Math.hypot(w, x, y, z); w *= n; x *= n; y *= n; z *= n;
    const tx = B[o + 9], ty = B[o + 10], tz = B[o + 11], q = j * 8;   // dual part = 0.5 * (0, t) * q
    Q[q] = w; Q[q + 1] = x; Q[q + 2] = y; Q[q + 3] = z;
    Q[q + 4] = -0.5 * (tx * x + ty * y + tz * z); Q[q + 5] = 0.5 * (tx * w + ty * z - tz * y); Q[q + 6] = 0.5 * (-tx * z + ty * w + tz * x); Q[q + 7] = 0.5 * (tx * y - ty * x + tz * w);
  }
  return Q;
}
function nodeDQS(C, B, X) {
  const { N, nodes, nodeJoints: J, nodeWeights: W } = C, Q = boneDQ(B, B.length / 12);
  for (let n = 0; n < N; n++) {
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    for (let k = 0; k < 4; k++) {
      const w = W[n * 4 + k]; if (!w) continue; const q = J[n * 4 + k] * 8;
      if (k === 0 || !(a0 || a1 || a2 || a3)) { r0 = Q[q]; r1 = Q[q + 1]; r2 = Q[q + 2]; r3 = Q[q + 3]; }
      const sg = Q[q] * r0 + Q[q + 1] * r1 + Q[q + 2] * r2 + Q[q + 3] * r3 < 0 ? -w : w;   // shortest path
      a0 += sg * Q[q]; a1 += sg * Q[q + 1]; a2 += sg * Q[q + 2]; a3 += sg * Q[q + 3]; b0 += sg * Q[q + 4]; b1 += sg * Q[q + 5]; b2 += sg * Q[q + 6]; b3 += sg * Q[q + 7];
    }
    const nl = 1 / Math.hypot(a0, a1, a2, a3); a0 *= nl; a1 *= nl; a2 *= nl; a3 *= nl; b0 *= nl; b1 *= nl; b2 *= nl; b3 *= nl;
    const px = nodes[n * 3], py = nodes[n * 3 + 1], pz = nodes[n * 3 + 2];
    // rotate p by (a0, a1..a3), then add t = 2 * (b * conj(a)).vec
    const cx = a2 * pz - a3 * py + a0 * px, cy = a3 * px - a1 * pz + a0 * py, cz = a1 * py - a2 * px + a0 * pz;
    const rx = px + 2 * (a2 * cz - a3 * cy), ry = py + 2 * (a3 * cx - a1 * cz), rz = pz + 2 * (a1 * cy - a2 * cx);
    const tx = 2 * (-b0 * a1 + b1 * a0 - b2 * a3 + b3 * a2), ty = 2 * (-b0 * a2 + b1 * a3 + b2 * a0 - b3 * a1), tz = 2 * (-b0 * a3 - b1 * a2 + b2 * a1 + b3 * a0);
    X[n * 3] = rx + tx; X[n * 3 + 1] = ry + ty; X[n * 3 + 2] = rz + tz;
  }
}
export function nodeLBS(C, B, X) {
  if (C.dq) return nodeDQS(C, B, X);
  const { N, nodes, nodeJoints: J, nodeWeights: W } = C;
  for (let n = 0; n < N; n++) {
    const x = nodes[n * 3], y = nodes[n * 3 + 1], z = nodes[n * 3 + 2]; let a = 0, b = 0, c = 0;
    for (let k = 0; k < 4; k++) {
      const w = W[n * 4 + k]; if (!w) continue; const o = J[n * 4 + k] * 12;
      a += w * (B[o] * x + B[o + 3] * y + B[o + 6] * z + B[o + 9]);
      b += w * (B[o + 1] * x + B[o + 4] * y + B[o + 7] * z + B[o + 10]);
      c += w * (B[o + 2] * x + B[o + 5] * y + B[o + 8] * z + B[o + 11]);
    }
    X[n * 3] = a; X[n * 3 + 1] = b; X[n * 3 + 2] = c;
  }
}

// tet deformation gradient (row-major 3x3) of tet t for node positions X into f
export function tetF(C, X, t, f) {
  const { tets, grad } = C; f.fill(0);
  for (let i = 0; i < 4; i++) {
    const n = tets[t * 4 + i] * 3, g = t * 12 + i * 3;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) f[a * 3 + b] += X[n + a] * grad[g + b];
  }
}

// node affine maps from positions X: F_node = volume-weighted mean of incident tet F (continuous field, NOT clamped:
// the shader clamps each splat's blended F); M = [F | X - F x_rest], out: N*12 (F column-major, then t)
export function makeNodeMaps(C, X, out, scratch) {
  // per-tet F unrolled (kim 2026-11-21, docs/perf.md 3c: 57% of the viewer's main thread); same summation order as tetF (i = 0..3 into
  // zeroed accumulators) and the same Fn scatter, so the maps are bit-identical (both cages, Node); 1.44 -> 0.53 ms (r2)
  const { N, T, tets, vol, nodes, grad } = C; const Fn = scratch.Fn, Wn = scratch.Wn;
  Fn.fill(0);
  for (let t = 0; t < T; t++) {
    let a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0, k = 0;
    for (let i = 0; i < 4; i++) { const n = tets[t * 4 + i] * 3, q = t * 12 + i * 3, x = X[n], y = X[n + 1], z = X[n + 2], g0 = grad[q], g1 = grad[q + 1], g2 = grad[q + 2];
      a += x * g0; b += x * g1; c += x * g2; d += y * g0; e += y * g1; f += y * g2; g += z * g0; h += z * g1; k += z * g2; }
    const v = vol[t];
    for (let i = 0; i < 4; i++) { const n = tets[t * 4 + i] * 9;
      Fn[n] += v * a; Fn[n + 1] += v * b; Fn[n + 2] += v * c; Fn[n + 3] += v * d; Fn[n + 4] += v * e; Fn[n + 5] += v * f; Fn[n + 6] += v * g; Fn[n + 7] += v * h; Fn[n + 8] += v * k; }
  }
  for (let n = 0; n < N; n++) {
    const o = n * 12, s = 1 / (Wn[n] || 1), xr = nodes[n * 3], yr = nodes[n * 3 + 1], zr = nodes[n * 3 + 2];
    for (let a = 0; a < 3; a++) {
      const f0 = Fn[n * 9 + a * 3] * s, f1 = Fn[n * 9 + a * 3 + 1] * s, f2 = Fn[n * 9 + a * 3 + 2] * s;
      out[o + a] = f0; out[o + 3 + a] = f1; out[o + 6 + a] = f2;
      out[o + 9 + a] = X[n * 3 + a] - (f0 * xr + f1 * yr + f2 * zr);
    }
  }
}
export function makeScratch(C) {
  const Wn = new Float64Array(C.N);
  for (let t = 0; t < C.T; t++) for (let c = 0; c < 4; c++) Wn[C.tets[t * 4 + c]] += C.vol[t];
  return { Fn: new Float64Array(C.N * 9), Wn, f9: new Float64Array(9) };
}

// corrective rest (kim E7 / tim 2026-11-19): nodesC = nodes + off; per tet F0 (corrected-rest F) and F0^-1; with Kg/Hg (corrFold),
// the folded per-tet gradients Kg_i = F0^-T g_i, Hg_i = F0 g_i. Shared by cage_worker.js (sync) and corr_worker.js (?corr_async=1).
export function restFold(C, off, nodesC, F0, F0i, Kg, Hg) {
  const { N, T, tets, grad, nodes } = C;
  for (let i = 0; i < N * 3; i++) nodesC[i] = nodes[i] + off[i];
  for (let t = 0; t < T; t++) {   // no per-tet subarray views (GC churn in the browser worker; kim)
    const o = t * 9; let a = 0, b = 0, c = 0, d = 0, e = 0, g = 0, h = 0, k = 0, l = 0;
    for (let i = 0; i < 4; i++) { const n = tets[t * 4 + i] * 3, q = t * 12 + i * 3, x = nodesC[n], y = nodesC[n + 1], z = nodesC[n + 2], g0 = grad[q], g1 = grad[q + 1], g2 = grad[q + 2];
      a += x * g0; b += x * g1; c += x * g2; d += y * g0; e += y * g1; g += y * g2; h += z * g0; k += z * g1; l += z * g2; }
    F0[o] = a; F0[o + 1] = b; F0[o + 2] = c; F0[o + 3] = d; F0[o + 4] = e; F0[o + 5] = g; F0[o + 6] = h; F0[o + 7] = k; F0[o + 8] = l;
    const A = e * l - g * k, B_ = g * h - d * l, C_ = d * k - e * h, det = a * A + b * B_ + c * C_, iv = 1 / det;
    F0i[o] = A * iv; F0i[o + 1] = (c * k - b * l) * iv; F0i[o + 2] = (b * g - c * e) * iv;
    F0i[o + 3] = B_ * iv; F0i[o + 4] = (a * l - c * h) * iv; F0i[o + 5] = (c * d - a * g) * iv;
    F0i[o + 6] = C_ * iv; F0i[o + 7] = (b * h - a * k) * iv; F0i[o + 8] = (a * e - b * d) * iv;
    if (Kg) {
      for (let i = 0; i < 4; i++) { const g = t * 12 + i * 3, g0 = grad[g], g1 = grad[g + 1], g2 = grad[g + 2];
        for (let r = 0; r < 3; r++) {
          Kg[g + r] = F0i[o + r] * g0 + F0i[o + 3 + r] * g1 + F0i[o + 6 + r] * g2;     // (F0^-T g)_r
          Hg[g + r] = F0[o + r * 3] * g0 + F0[o + r * 3 + 1] * g1 + F0[o + r * 3 + 2] * g2;            // (F0 g)_r
        } }
    }
  }
}
