// cage_c.js: drop-in for the demo's sim/cage_worker.js (same messages) with the per-step work in C (light/core/cage.c -> cage.wasm).
// Init is the JS one (tet weights, cage_sparse.js sparseFactor), copied into the C side; only the path the page uses
// (sparse, fastLocal, handles; no corrective / volume term), else it says so and the page should use ?cage=js. (jack 2026-12-21)
import { sparseFactor } from "./sim/cage_sparse.js";
// (jack 2026-12-23, jason) the wasm fetch: 3 tries, 0.3 s then 0.6 s apart
const retry = async (f) => { for (let k = 0; ; k++) { try { return await f(); } catch (e) { if (k >= 2) throw e; await new Promise((ok) => setTimeout(ok, 300 * (k + 1))); } } };
let X = null, mem = null, C = null, iters = 3, N = 0, J = 0;
self.onmessage = async (e) => {
  const d = e.data;
  if (d.type === "init") {
    if (d.corr || d.corrPort || d.volK || C?.dq) throw new Error("cage_c.js: corrective / volume / dq not supported (use ?cage=js)");
    C = d.cage; iters = d.iters ?? 3; N = C.N; const T = C.T, tetW = d.tetW ?? C.tetW ?? null;
    if (tetW) { const v = new Float32Array(T); for (let t = 0; t < T; t++) v[t] = C.vol[t] * tetW[t]; C = { ...C, vol: v }; }   // as cage_worker.js (float32)
    const SP = sparseFactor(C, d.sparsePerm ? { perm: d.sparsePerm } : {}), hs = d.handles?.length ? Int32Array.from(d.handles) : new Int32Array(0);
    const hb = d.handleBone?.length ? Int32Array.from(d.handleBone) : new Int32Array(hs.length).fill(-1); J = C.J;
    const bytes = await retry(async () => { const r = await fetch(new URL("./cage.wasm", import.meta.url)); if (!r.ok) throw new Error("cage.wasm HTTP " + r.status); return r.arrayBuffer(); }); mem = new WebAssembly.Memory({ initial: 256, maximum: 4096 });
    // synchronous compile (22 KB): no event-loop turn, so hosts that only run promise jobs (the Mac app) work too
    X = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory: mem } }).exports; X.cg_setup(N, T, SP.nnz, hs.length, J);
    const put = (k, K, a) => new K(mem.buffer, X.cg_ptr(k), a.length).set(a);
    put(0, Int32Array, C.tets); put(1, Float64Array, C.grad); put(2, Float64Array, C.vol); put(3, Float32Array, C.anchorW); put(4, Float32Array, C.nodes); put(5, Uint16Array, C.nodeJoints); put(6, Float32Array, C.nodeWeights);
    put(7, Int32Array, SP.perm); put(8, Int32Array, SP.Lp); put(9, Int32Array, SP.Li.subarray(0, SP.nnz)); put(10, Float64Array, SP.Lx.subarray(0, SP.nnz)); put(11, Int32Array, hs); put(12, Int32Array, hb);
    self.postMessage({ type: "ready", sparseNnz: SP.nnz, c: true }); return;
  }
  if (d.type !== "frame" || !X) return;
  const t0 = performance.now(); new Float32Array(mem.buffer, X.cg_ptr(13), J * 12).set(d.bones); X.cg_frame(iters);
  const res = d.res; res.set(new Float32Array(mem.buffer, X.cg_ptr(14), N * 3));
  self.postMessage({ type: "res", res, bones: d.bones, ms: performance.now() - t0, corrMs: 0 }, [res.buffer, d.bones.buffer]);
};
