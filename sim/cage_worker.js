// Cage deformer worker (see cage.js). Per frame: node LBS from the bone skin matrices, warm-started ARAP
// (local: per-tet rotation by Mueller et al. 2016's rotation extraction, warm-started per tet; global: the constant
// matrix K + diag(anchor_w), prefactorised offline as a banded Cholesky in RCM order), then per node the continuous
// deformation field F (volume-weighted mean of incident tets) with the stretch clamped, and the node's affine map.
import { nodeLBS, restFold } from "./cage_core.js";
import { Corrective } from "./corrective.js";
import { sparseFactor, sparseSolve } from "./cage_sparse.js";
// opt-in speed-ups (kim 2026-11-20, jason; results equal to rounding): sparse = the global step on a minimum-degree sparse
// Cholesky built at init (cage_sparse.js) instead of the RCM band; fastLocal = the plain local step unrolled over float64 copies
// of grad / vol (no corrective F0, no volume term, no handles change)
let SP = null, fastLocal = false, G64 = null, V64 = null;
let C = null, X, Xl, Q, rhs, y, Lb, Ut, y3, first0, lastK, iters = 3, first = true;
// optional pose-space corrective (kim, E7; off unless a frame carries d.restOff): a pose-dependent REST shape, rest nodes + restOff
// (N*3, rest space). Node LBS of the corrected rest is the anchor target and the local step targets R F0 per tet
// (F0 = corrected-rest deformation, R = rotation of F F0^-1); same prefactorised global matrix. res stays relative to the
// PLAIN node LBS, so the main thread composes it exactly as before.
let useF0 = false, F0 = null, F0i = null, XlPlain = null, nodesC = null, Cc = null;
// corrFold (tim 2026-11-19, opt-in ?corr_fold=1, exact): fold F0 into per-tet gradients once per predict, Kg_i = F0^-T g_i
// (so sum x_i Kg_i^T = F F0^-1) and Hg_i = F0 g_i (so R F0 g_i = R Hg_i): the corrected local step then costs the same as the plain one
let corrFold = false, Kg = null, Hg = null;
// ?corr_async=1 (tim 2026-11-19): predict + restFold run in corr_worker.js (port); the newest folded rest is swapped in per solve
let corrPort = null, corrPend = false, corrIn = null, corrSince = 0, corrMs = 0;
// live corrective (r2_v7): init may carry corr (corrective.js parseCorr); the worker then predicts restOff from the bones itself
let corr = null, corrEvery = 2, corrN = 0, corrOff = null;
// limb handles (tim / damian 2026-11-19, opt-in): nodes skinned mostly to the distal limb (wrist/paw, ankle/paw) are pinned to
// their LBS position after every ARAP iteration, so an authored paw fold reaches the render (the free cage kept ~25% of it)
let handles = null, handleBone = null, curBones = null;
// volume term (tim 2026-11-19, v8 item 2, opt-in cage.vol_k = k): projective, per tet E += k vol |F - F det(F)^-1/3|^2, i.e. the local target
// becomes (R + k F det^-1/3) / (1 + k); exact only with the cage exported with anchor_w / (1 + k) (the prefactorised K + diag(w) is
// unchanged up to that scale). det <= 0: the rotation only. Plain path only (not with a corrective's F0 yet).
let volK = 0, volMode = 0; const VT = new Float64Array(9), PV = new Float64Array(9), SS = new Float64Array(9), EV = new Float64Array(9);
// volMode 1 ("eig"): P = R V diag(s') V^T, S = sym(R^T F) = V diag(s) V^T; s' = s with the compressed axes (s < 1) scaled by a
// common c = det^(-1/m) so that det = 1 (damian: stretched axes untouched; the shader clamp throws away stretch above 1.28 anyway)
function volProject(R, F, out) {
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) SS[i * 3 + j] = R[i] * F[j] + R[3 + i] * F[3 + j] + R[6 + i] * F[6 + j];   // R^T F
  for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) { const m = 0.5 * (SS[i * 3 + j] + SS[j * 3 + i]); SS[i * 3 + j] = m; SS[j * 3 + i] = m; }
  EV.fill(0); EV[0] = EV[4] = EV[8] = 1;
  for (let sw = 0; sw < 4; sw++) for (let k = 0; k < 3; k++) {
    const p = k === 2 ? 1 : 0, q = k === 0 ? 1 : 2, apq = SS[p * 3 + q]; if (Math.abs(apq) < 1e-12) continue;
    const th = (SS[q * 3 + q] - SS[p * 3 + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), sn = t * c;
    for (let r = 0; r < 3; r++) { const a1 = SS[r * 3 + p], a2 = SS[r * 3 + q]; SS[r * 3 + p] = c * a1 - sn * a2; SS[r * 3 + q] = sn * a1 + c * a2; }
    for (let r = 0; r < 3; r++) { const a1 = SS[p * 3 + r], a2 = SS[q * 3 + r]; SS[p * 3 + r] = c * a1 - sn * a2; SS[q * 3 + r] = sn * a1 + c * a2; }
    for (let r = 0; r < 3; r++) { const a1 = EV[r * 3 + p], a2 = EV[r * 3 + q]; EV[r * 3 + p] = c * a1 - sn * a2; EV[r * 3 + q] = sn * a1 + c * a2; }
  }
  // damian: grow only the compressed axes (s < 1) by a common factor c until det = 1; stretched axes are left alone
  const s0 = Math.max(SS[0], 1e-4), s1 = Math.max(SS[4], 1e-4), s2 = Math.max(SS[8], 1e-4), det = s0 * s1 * s2;
  let d0 = s0, d1 = s1, d2 = s2;
  if (det < 1) { let pc = 1, m = 0; if (s0 < 1) { pc *= s0; m++; } if (s1 < 1) { pc *= s1; m++; } if (s2 < 1) { pc *= s2; m++; }
    const c = Math.pow(1 / det, 1 / m); if (s0 < 1) d0 = s0 * c; if (s1 < 1) d1 = s1 * c; if (s2 < 1) d2 = s2 * c; }
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) SS[i * 3 + j] = EV[i * 3] * d0 * EV[j * 3] + EV[i * 3 + 1] * d1 * EV[j * 3 + 1] + EV[i * 3 + 2] * d2 * EV[j * 3 + 2];   // V D V^T
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[i * 3 + j] = R[i * 3] * SS[j] + R[i * 3 + 1] * SS[3 + j] + R[i * 3 + 2] * SS[6 + j];   // R (V D V^T)
}   // handleBone[i] >= 0: node follows that bone RIGIDLY (rest -> pose map)

self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "init") {
    C = d.cage; iters = d.iters ?? 3; handles = d.handles?.length ? Int32Array.from(d.handles) : null; handleBone = d.handleBone?.length ? Int32Array.from(d.handleBone) : null; volK = +(d.volK ?? 0) || 0; volMode = d.volMode === "eig" ? 1 : 0; corr = d.corr ? new Corrective(d.corr, C) : null; corrEvery = d.corrEvery ?? 2; corrN = 0; corrOff = null; corrFold = !!d.corrFold;
    corrPort = d.corrPort ?? null; corrPend = false; corrIn = null; corrSince = 0;
    if (corrPort) { corrFold = true; corrPort.onmessage = (ev) => { if (ev.data.type === "rest") { corrIn = ev.data; corrPend = false; corrMs = ev.data.ms; } }; }
    // opt-in corrective shaping (kim; jason / damian 2026-11-19): corrGain {ears, face, earJ, faceJ} = per-region gain on the
    // predicted offsets (?corr_g_ears / ?corr_g_face); corrRigid {mode: 1, joints} = face offsets -> best-fit rigid (?corr_rigid_head=1)
    if (corr && d.corrGain) corr.setGains(d.corrGain.ears, d.corrGain.face, d.corrGain.earJ, d.corrGain.faceJ);
    if (corr && d.corrRigid?.mode === 1) corr.setRigid(d.corrRigid.joints);
    const N = C.N, T = C.T, B = C.B;
    X = new Float64Array(N * 3); Xl = new Float64Array(N * 3); rhs = new Float64Array(N * 3); y = new Float64Array(N);
    Q = new Float64Array(T * 4); for (let t = 0; t < T; t++) Q[t * 4 + 3] = 1;
    Lb = C.Lband;
    Ut = new Float64Array(N * (B + 1));                                   // transposed band: Ut[i*(B+1)+k] = L[i+k, i]
    for (let i = 0; i < N; i++) for (let k = 0; k <= B && i + k < N; k++) Ut[i * (B + 1) + k] = Lb[(i + k) * (B + 1) + B - k];
    y3 = new Float64Array(N * 3);
    first0 = new Int32Array(N); lastK = new Int32Array(N);                // skyline bounds
    for (let i = 0; i < N; i++) { let j = Math.max(0, i - B); while (j < i && Math.abs(Lb[i * (B + 1) + B - i + j]) < 1e-12) j++; first0[i] = j; }
    for (let i = 0; i < N; i++) { let k = Math.min(B, N - 1 - i); while (k > 0 && Math.abs(Ut[i * (B + 1) + k]) < 1e-12) k--; lastK[i] = k; }
    // per-tet stiffness (kim 2026-11-20, jason / tim: soft cross-leg bridge tets): tetW (T floats, default all 1) scales each tet's ARAP
    // energy, i.e. its volume in both K and the local-step rhs. The worker's own copy of vol only (the main thread's node-F averaging keeps
    // the geometric volumes). K changes, so the shipped band factor no longer applies: weights imply the sparse factor (built from vol).
    // All 1 -> vol unchanged bit for bit -> identical output
    const tetW = d.tetW ?? C.tetW ?? null;   // cage.bin v2 carries it (parseCage); an explicit init field overrides
    if (tetW) {
      const w = tetW; if (w.length !== C.T) throw new Error(`cage_worker: tetW has ${w.length} entries, cage has ${C.T} tets`);
      const v = new Float32Array(C.T); for (let t = 0; t < C.T; t++) v[t] = C.vol[t] * w[t];
      C = { ...C, vol: v };
    }
    // volExact (jack 2026-11-23, plush body): the volume term made exact as its note above says: anchor_w / (1 + k) in both the
    // matrix and the rhs, so the ARAP + volume energy is not diluted against the skin anchors. Needs a fresh factor (sparse, at init only).
    const volExact = volK > 0 && !!d.volExact;
    // volKeep: node indices (paws / head) that keep their full anchor (soft), so the extremities still follow the bones
    if (volExact) { const a = new Float32Array(C.N); for (let n = 0; n < C.N; n++) a[n] = C.anchorW[n] / (1 + volK);
      if (d.volKeep) for (const n of d.volKeep) a[n] = C.anchorW[n]; C = { ...C, anchorW: a }; }
    SP = d.sparse || tetW || volExact ? sparseFactor(C, d.sparsePerm ? { perm: d.sparsePerm } : {}) : null;   // sparsePerm: a precomputed order (cage_order.py), else minimum degree
    fastLocal = !!d.fastLocal;
    // with a corrective, fastLocal runs the corrFold form (exact: tim's fold of F0 into per-tet gradients Kg / Hg), so the
    // corrected local step costs the same as the plain one (kim 2026-11-20, jason: corrective on A0 at >= 50 solves/s sync)
    if (fastLocal && corr) corrFold = true;
    if (fastLocal) { G64 = Float64Array.from(C.grad); V64 = Float64Array.from(C.vol); }
    self.postMessage({ type: "ready", ...(SP ? { sparseNnz: SP.nnz } : {}) }); return;
  }
  if (d.type === "conv" && C && X) {                     // debug (CageRig.probeConv): distance of the last solve from converged
    const X0 = X.slice(), Q0 = Q.slice(); arap(40); const e = new Float64Array(C.N);
    for (let n = 0; n < C.N; n++) e[n] = Math.hypot(X[n * 3] - X0[n * 3], X[n * 3 + 1] - X0[n * 3 + 1], X[n * 3 + 2] - X0[n * 3 + 2]);
    X.set(X0); Q.set(Q0); self.postMessage({ type: "conv", err: e }); return;   // state restored
  }
  if (d.type !== "frame" || !C) return;
  curBones = d.bones;
  // in: d.bones (transferred), d.res (a buffer to fill, transferred); out: the residual ARAP - LBS per node, both buffers back
  const t0 = performance.now();
  let off = d.restOff, fresh = true;
  if (!off && corr) {                                    // live: predict every corrEvery-th solve, reuse the corrected rest in between
    if (!corrOff || corrN % corrEvery === 0) corrOff = corr.predict(d.bones); else fresh = false;
    corrN++; off = corrOff;
  }
  if (corrPort) {                                        // async corrective: swap in the newest folded rest, request the next one
    if (corrIn) {
      if (nodesC && Kg) corrPort.postMessage({ type: "recycle", nodesC, Kg, Hg }, [nodesC.buffer, Kg.buffer, Hg.buffer]);
      nodesC = corrIn.nodesC; Kg = corrIn.Kg; Hg = corrIn.Hg; Cc = { ...C, nodes: nodesC }; XlPlain ??= new Float64Array(C.N * 3); corrIn = null;
    }
    if (!corrPend && ++corrSince >= corrEvery) { corrPort.postMessage({ type: "predict", bones: d.bones.slice() }); corrPend = true; corrSince = 0; }
    useF0 = !!Kg; fresh = false;
  } else useF0 = !!off;
  if (useF0) { if (fresh) setRest(off); } else nodeLBS(C, d.bones, Xl);
  if (useF0) { nodeLBS(Cc, d.bones, Xl); nodeLBS(C, d.bones, XlPlain); }
  if (first) { X.set(Xl); arap(25); first = false; } else arap(iters);
  const base = useF0 ? XlPlain : Xl, res = d.res; for (let i = 0; i < res.length; i++) res[i] = X[i] - base[i];
  self.postMessage({ type: "res", res, bones: d.bones, ms: performance.now() - t0, corrMs }, [res.buffer, d.bones.buffer]);
};

// tet deformation gradient F (row-major 3x3) into f
function tetF(t, f) {
  const { tets, grad } = C; f.fill(0);
  for (let i = 0; i < 4; i++) {
    const n = tets[t * 4 + i] * 3, g = t * 12 + i * 3;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) f[a * 3 + b] += X[n + a] * grad[g + b];
  }
}
function tetFg(t, f, gr) {   // tetF with per-tet gradients gr (corrFold's Kg)
  const tets = C.tets; f.fill(0);
  for (let i = 0; i < 4; i++) {
    const n = tets[t * 4 + i] * 3, g = t * 12 + i * 3;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) f[a * 3 + b] += X[n + a] * gr[g + b];
  }
}
const f9 = new Float64Array(9);
function extractRotation(t, F) {        // Mueller et al. 2016, 2 iterations from the previous frame's rotation
  let qx = Q[t * 4], qy = Q[t * 4 + 1], qz = Q[t * 4 + 2], qw = Q[t * 4 + 3];
  for (let k = 0; k < 1; k++) {                         // 1 refinement per ARAP iteration (warm-started)
    const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
    const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
    const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
    // omega = sum_c (R col c) x (F col c) / (|sum_c R col c . F col c| + eps)
    const ox = (r10 * F[6] - r20 * F[3]) + (r11 * F[7] - r21 * F[4]) + (r12 * F[8] - r22 * F[5]);
    const oy = (r20 * F[0] - r00 * F[6]) + (r21 * F[1] - r01 * F[7]) + (r22 * F[2] - r02 * F[8]);
    const oz = (r00 * F[3] - r10 * F[0]) + (r01 * F[4] - r11 * F[1]) + (r02 * F[5] - r12 * F[2]);
    const dn = Math.abs(r00 * F[0] + r10 * F[3] + r20 * F[6] + r01 * F[1] + r11 * F[4] + r21 * F[7] + r02 * F[2] + r12 * F[5] + r22 * F[8]) + 1e-9;
    // first-order update q <- normalize(q + 0.5 (omega,0) * q): exact enough for the small warm-started corrections
    const dx = 0.5 * ox / dn, dy = 0.5 * oy / dn, dz = 0.5 * oz / dn;
    const nx = qx + dx * qw + dy * qz - dz * qy, ny = qy - dx * qz + dy * qw + dz * qx, nz = qz + dx * qy - dy * qx + dz * qw, nw = qw - dx * qx - dy * qy - dz * qz;
    const inv = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw); qx = nx * inv; qy = ny * inv; qz = nz * inv; qw = nw * inv;
  }
  Q[t * 4] = qx; Q[t * 4 + 1] = qy; Q[t * 4 + 2] = qz; Q[t * 4 + 3] = qw;
  const R = R9;                                          // preallocated: no per-tet garbage
  R[0] = 1 - 2 * (qy * qy + qz * qz); R[1] = 2 * (qx * qy - qw * qz); R[2] = 2 * (qx * qz + qw * qy);
  R[3] = 2 * (qx * qy + qw * qz); R[4] = 1 - 2 * (qx * qx + qz * qz); R[5] = 2 * (qy * qz - qw * qx);
  R[6] = 2 * (qx * qz - qw * qy); R[7] = 2 * (qy * qz + qw * qx); R[8] = 1 - 2 * (qx * qx + qy * qy);
  return R;
}
const R9 = new Float64Array(9), G9 = new Float64Array(9), RF = new Float64Array(9);
function setRest(off) {                                  // corrected rest nodes, per-tet F0 and its inverse (+ the fold, corrFold)
  const { N, T } = C;
  if (!F0) { F0 = new Float64Array(T * 9); F0i = new Float64Array(T * 9); XlPlain = new Float64Array(N * 3); nodesC = new Float32Array(N * 3); Cc = { ...C, nodes: nodesC }; }
  if (corrFold && !Kg) { Kg = new Float64Array(T * 12); Hg = new Float64Array(T * 12); }
  restFold(C, off, nodesC, F0, F0i, corrFold ? Kg : null, Hg);
}
function arap(it) {
  const { N, T, tets, grad, vol, anchorW: w, perm, B } = C;
  for (let k = 0; k < it; k++) {
    for (let i = 0; i < N * 3; i++) rhs[i] = w[(i / 3) | 0] * Xl[i];
    if (fastLocal && !(volK > 0) && (!useF0 || (corrFold && Kg))) { if (useF0) localFast(T, tets, Kg, Hg); else localFast(T, tets, G64, G64); }
    else for (let t = 0; t < T; t++) {
      let R, v = vol[t], gr = grad;
      if (useF0 && corrFold) { tetFg(t, f9, Kg); R = extractRotation(t, f9); gr = Hg; }   // = the F0 branch below, folded
      else if (useF0) { tetF(t, f9);                                       // R = rot(F F0^-1); target R F0
        const o = t * 9;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) G9[a * 3 + b] = f9[a * 3] * F0i[o + b] + f9[a * 3 + 1] * F0i[o + 3 + b] + f9[a * 3 + 2] * F0i[o + 6 + b];
        const Rr = extractRotation(t, G9);
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) RF[a * 3 + b] = Rr[a * 3] * F0[o + b] + Rr[a * 3 + 1] * F0[o + 3 + b] + Rr[a * 3 + 2] * F0[o + 6 + b];
        R = RF;
      } else {
        tetF(t, f9); R = extractRotation(t, f9);
        if (volK > 0) {                                   // blend toward the unit-volume version of the current F
          const dt = f9[0] * (f9[4] * f9[8] - f9[5] * f9[7]) - f9[1] * (f9[3] * f9[8] - f9[5] * f9[6]) + f9[2] * (f9[3] * f9[7] - f9[4] * f9[6]);
          if (dt > 1e-6 && volMode === 1) { volProject(R, f9, PV); const nr = 1 / (1 + volK); for (let q = 0; q < 9; q++) VT[q] = (R[q] + volK * PV[q]) * nr; R = VT; }
          else if (dt > 1e-6) { const sc = volK / Math.cbrt(dt), nr = 1 / (1 + volK); for (let q = 0; q < 9; q++) VT[q] = (R[q] + sc * f9[q]) * nr; R = VT; }
          else { const nr = 1 / (1 + volK); for (let q = 0; q < 9; q++) VT[q] = R[q] * (1 + volK) * nr; R = VT; }
        }
      }
      for (let i = 0; i < 4; i++) {                      // rhs_n += vol R g_i
        const n = tets[t * 4 + i] * 3, g = t * 12 + i * 3, g0 = gr[g], g1 = gr[g + 1], g2 = gr[g + 2];
        rhs[n] += v * (R[0] * g0 + R[1] * g1 + R[2] * g2); rhs[n + 1] += v * (R[3] * g0 + R[4] * g1 + R[5] * g2); rhs[n + 2] += v * (R[6] * g0 + R[7] * g1 + R[8] * g2);
      }
    }
    if (SP) sparseSolve(SP, rhs, X);
    // banded Cholesky solve in RCM order, all 3 coordinates at once: L L^T x = P rhs
    else { for (let i = 0; i < N; i++) {
      const pi = perm[i] * 3; let s0 = rhs[pi], s1 = rhs[pi + 1], s2 = rhs[pi + 2];
      const j0 = first0[i], row = i * (B + 1) + B - i;
      for (let j = j0; j < i; j++) { const l = Lb[row + j], jj = j * 3; s0 -= l * y3[jj]; s1 -= l * y3[jj + 1]; s2 -= l * y3[jj + 2]; }
      const dd = Lb[row + i]; y3[i * 3] = s0 / dd; y3[i * 3 + 1] = s1 / dd; y3[i * 3 + 2] = s2 / dd;
    }
    for (let i = N - 1; i >= 0; i--) {
      let s0 = y3[i * 3], s1 = y3[i * 3 + 1], s2 = y3[i * 3 + 2]; const base = i * (B + 1), kmax = lastK[i];
      for (let k = 1; k <= kmax; k++) { const l = Ut[base + k], jj = (i + k) * 3; s0 -= l * y3[jj]; s1 -= l * y3[jj + 1]; s2 -= l * y3[jj + 2]; }
      const dd = Ut[base]; y3[i * 3] = s0 / dd; y3[i * 3 + 1] = s1 / dd; y3[i * 3 + 2] = s2 / dd;
      const pi = perm[i] * 3; X[pi] = y3[i * 3]; X[pi + 1] = y3[i * 3 + 1]; X[pi + 2] = y3[i * 3 + 2];
    } }
    if (handles) for (let h = 0; h < handles.length; h++) {   // limb handles follow their bones
      const n = handles[h], o = n * 3, j = handleBone ? handleBone[h] : -1;
      if (j < 0 || !curBones) { X[o] = Xl[o]; X[o + 1] = Xl[o + 1]; X[o + 2] = Xl[o + 2]; continue; }
      const B = curBones, b = j * 12, x = C.nodes[o], y = C.nodes[o + 1], z = C.nodes[o + 2];
      X[o] = B[b] * x + B[b + 3] * y + B[b + 6] * z + B[b + 9]; X[o + 1] = B[b + 1] * x + B[b + 4] * y + B[b + 7] * z + B[b + 10]; X[o + 2] = B[b + 2] * x + B[b + 5] * y + B[b + 8] * z + B[b + 11];
    }
  }
}

// fastLocal: the plain local step (F, one warm-started rotation refinement, rhs += vol R g_i) unrolled, same arithmetic
function localFast(T, tets, G, H) {   // F from gradients G, rhs from H (plain: both the cage's; corrFold: Kg / Hg)
  const V = V64, same = G === H;
  for (let t = 0; t < T; t++) {
    const t4 = t * 4, g = t * 12;
    const n0 = tets[t4] * 3, n1 = tets[t4 + 1] * 3, n2 = tets[t4 + 2] * 3, n3 = tets[t4 + 3] * 3;
    const a0 = G[g], a1 = G[g + 1], a2 = G[g + 2], b0 = G[g + 3], b1 = G[g + 4], b2 = G[g + 5];
    const c0 = G[g + 6], c1 = G[g + 7], c2 = G[g + 8], d0 = G[g + 9], d1 = G[g + 10], d2 = G[g + 11];
    const x0 = X[n0], y0 = X[n0 + 1], z0 = X[n0 + 2], x1 = X[n1], y1 = X[n1 + 1], z1 = X[n1 + 2];
    const x2 = X[n2], y2 = X[n2 + 1], z2 = X[n2 + 2], x3 = X[n3], y3_ = X[n3 + 1], z3 = X[n3 + 2];
    const F0 = x0 * a0 + x1 * b0 + x2 * c0 + x3 * d0, F1 = x0 * a1 + x1 * b1 + x2 * c1 + x3 * d1, F2 = x0 * a2 + x1 * b2 + x2 * c2 + x3 * d2;
    const F3 = y0 * a0 + y1 * b0 + y2 * c0 + y3_ * d0, F4 = y0 * a1 + y1 * b1 + y2 * c1 + y3_ * d1, F5 = y0 * a2 + y1 * b2 + y2 * c2 + y3_ * d2;
    const F6 = z0 * a0 + z1 * b0 + z2 * c0 + z3 * d0, F7 = z0 * a1 + z1 * b1 + z2 * c1 + z3 * d1, F8 = z0 * a2 + z1 * b2 + z2 * c2 + z3 * d2;
    let qx = Q[t4], qy = Q[t4 + 1], qz = Q[t4 + 2], qw = Q[t4 + 3];
    {
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
      const ox = (r10 * F6 - r20 * F3) + (r11 * F7 - r21 * F4) + (r12 * F8 - r22 * F5);
      const oy = (r20 * F0 - r00 * F6) + (r21 * F1 - r01 * F7) + (r22 * F2 - r02 * F8);
      const oz = (r00 * F3 - r10 * F0) + (r01 * F4 - r11 * F1) + (r02 * F5 - r12 * F2);
      const dn = Math.abs(r00 * F0 + r10 * F3 + r20 * F6 + r01 * F1 + r11 * F4 + r21 * F7 + r02 * F2 + r12 * F5 + r22 * F8) + 1e-9;
      const dx = 0.5 * ox / dn, dy = 0.5 * oy / dn, dz = 0.5 * oz / dn;
      const nx = qx + dx * qw + dy * qz - dz * qy, ny = qy - dx * qz + dy * qw + dz * qx, nz = qz + dx * qy - dy * qx + dz * qw, nw = qw - dx * qx - dy * qy - dz * qz;
      const inv = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw); qx = nx * inv; qy = ny * inv; qz = nz * inv; qw = nw * inv;
    }
    Q[t4] = qx; Q[t4 + 1] = qy; Q[t4 + 2] = qz; Q[t4 + 3] = qw;
    const v = V[t];
    let h0 = a0, h1 = a1, h2 = a2, i0 = b0, i1 = b1, i2 = b2, j0 = c0, j1 = c1, j2 = c2, k0 = d0, k1 = d1, k2 = d2;
    if (!same) { h0 = H[g]; h1 = H[g + 1]; h2 = H[g + 2]; i0 = H[g + 3]; i1 = H[g + 4]; i2 = H[g + 5]; j0 = H[g + 6]; j1 = H[g + 7]; j2 = H[g + 8]; k0 = H[g + 9]; k1 = H[g + 10]; k2 = H[g + 11]; }
    const R0 = v * (1 - 2 * (qy * qy + qz * qz)), R1 = v * 2 * (qx * qy - qw * qz), R2 = v * 2 * (qx * qz + qw * qy);
    const R3 = v * 2 * (qx * qy + qw * qz), R4 = v * (1 - 2 * (qx * qx + qz * qz)), R5 = v * 2 * (qy * qz - qw * qx);
    const R6 = v * 2 * (qx * qz - qw * qy), R7 = v * 2 * (qy * qz + qw * qx), R8 = v * (1 - 2 * (qx * qx + qy * qy));
    rhs[n0] += R0 * h0 + R1 * h1 + R2 * h2; rhs[n0 + 1] += R3 * h0 + R4 * h1 + R5 * h2; rhs[n0 + 2] += R6 * h0 + R7 * h1 + R8 * h2;
    rhs[n1] += R0 * i0 + R1 * i1 + R2 * i2; rhs[n1 + 1] += R3 * i0 + R4 * i1 + R5 * i2; rhs[n1 + 2] += R6 * i0 + R7 * i1 + R8 * i2;
    rhs[n2] += R0 * j0 + R1 * j1 + R2 * j2; rhs[n2 + 1] += R3 * j0 + R4 * j1 + R5 * j2; rhs[n2 + 2] += R6 * j0 + R7 * j1 + R8 * j2;
    rhs[n3] += R0 * k0 + R1 * k1 + R2 * k2; rhs[n3 + 1] += R3 * k0 + R4 * k1 + R5 * k2; rhs[n3 + 2] += R6 * k0 + R7 * k1 + R8 * k2;
  }
}
