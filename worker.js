// one render thread. Thread 0 also loads the data, sets each frame up and reports; the others follow the frame counter in ctl (its second word says which stages run).
let X, t, nt, mem, A, F, LT, EY = null, C, V, SP, frames, NN, ctl, st, W, H, SW, SH, at, cs, sn, lit, bk, nb = 60, wn = null, strength;
const stages = (room) => (room ? [5, 0, 1, 2, 3, 4] : [0, 1, 2, 3, 4]);
function setView(v) { V = v; new Uint8Array(mem.buffer, X.source(0), SW * SH * 4).set(new Uint8Array(v.px)); new Float32Array(mem.buffer, X.source(1), v.dz.length).set(v.dz); wn = null; }
// SR: shadow size (m); 0.17 read too wide on the pale rug (QA #180)
const SR = 0.13;
function shade(px, pz, py = 0) { const d = [px - V.o[0], py - V.o[1], pz - V.o[2]], dt = (e) => d[0] * e[0] + d[1] * e[1] + d[2] * e[2], z = dt(V.z), f = V.f / wn[2]; X.shadow((SW / 2 - wn[0]) / wn[2] + dt(V.x) / z * f, (SH / 2 - wn[1]) / wn[2] + dt(V.y) / z * f, f / z * SR, f / z * SR * -V.z[1] * 1.1); }
onmessage = async ({ data: m }) => {
  if (m.init) { const i = m.init; ({ t, nt, W, H, SW, SH, ctl, st } = i); mem = i.memory ?? new WebAssembly.Memory({ initial: i.pages, maximum: 4096 }); X = (await WebAssembly.instantiate(i.module, { env: { memory: mem } })).exports; if (t) X.__stack_pointer.value = mem.buffer.byteLength - (t - 1) * 1048576 - 64;
    if (t) { Atomics.add(ctl, 2, 1); Atomics.notify(ctl, 2); let g = 0; for (;;) { Atomics.wait(ctl, 0, g); const v = Atomics.load(ctl, 0); if (v === g) continue; g = v; for (const k of stages(Atomics.load(ctl, 1))) X.stage(k, t); } }
    const h = new Int32Array(i.cage, 0, 2), NT = h[1]; NN = h[0]; X.setup(i.n, W, H, NN, NT, nt, SW, SH); if (i.band) X.band(...i.band); const put = (k, b, o = 0, n) => new Uint8Array(mem.buffer, X.ptr(k)).set(new Uint8Array(b, o, n)); put(0, i.splats); let o = 8; for (const [k, n] of [[4, NN * 12], [5, NT * 16], [6, NT * 48], [7, NT * 4]]) { put(k, i.cage, o, n); o += n; }
    if (i.anim) { A = new Float32Array(i.anim); frames = A.length / NN / 3; } const fl = (k, n) => new Float32Array(mem.buffer, X.ptr(k), n); F = fl(8, NN * 3); C = fl(9, 16); LT = fl(11, 21); EY = fl(12, 25); EY.set(i.eyes); SP = i.spine; bk = i.blink; lit = i.light; strength = i.shadow; cs = i.live ? 1 : Math.cos(i.yaw); sn = i.live ? 0 : Math.sin(i.yaw); at = i.live ? [0, 0] : i.at; fl(10, 4).set([cs, sn, ...at]); setView(i.view);
    if (!st) while (Atomics.load(ctl, 2) < nt - 1) await new Promise((r) => setTimeout(r, 5)); postMessage({ out: X.ptr(3), shared: !st }); return; }
  if (m.view) { setView(m.view); return; }
  // moved: any change; main.js (winRef) sends a new window only when it moved past its threshold
  const k0 = (m.go % frames) * NN * 3, T = [], w = m.win, moved = !wn || w.some((v, k) => v !== wn[k]); let a = performance.now(); if (moved) { wn = w; X.window(...w); }
  F.set(m.X ?? A.subarray(k0, k0 + NN * 3)); const back = m.X?.buffer; if (bk != null) EY[16] = +bk; else if (m.X) EY[16] = m.lid; else { const p = m.go - nb; EY[16] = p >= 0 && p <= 6 ? Math.sin(Math.PI * p / 6) : 0; if (p > 6) nb = m.go + 90 + Math.floor(270 * Math.random()); }
  SP.nodes.forEach((ids, j) => { let x = 0, y = 0, z = 0; for (const q of ids) { x += F[3 * q]; y += F[3 * q + 1]; z += F[3 * q + 2]; } x /= ids.length; y /= ids.length; z /= ids.length; LT[3 * j] = cs * x + sn * z + at[0]; LT[3 * j + 1] = y; LT[3 * j + 2] = -sn * x + cs * z + at[1]; }); LT.set([...SP.key, 0, SP.light?.dir_strength ?? 0.35, SP.light?.ao ?? 0.35, 1, lit, SP.light?.paw_ao ?? 1], 12);
  const mx = (LT[0] + LT[6]) / 2, mz = (LT[2] + LT[8]) / 2, dc = (mx - V.o[0]) * V.z[0] + (0.15 - V.o[1]) * V.z[1] + (mz - V.o[2]) * V.z[2]; C.set([...V.o, ...V.x, ...V.y, ...V.z, V.f / wn[2], Math.max(0.05, dc - 0.7), 65535 / 1.4, strength]); shade(mx + (SP.light?.shadow_off?.[0] ?? 0), mz + (SP.light?.shadow_off?.[1] ?? 0), m.sy ?? 0);   // lux: shadow a little away from the key light (lighting.json shadow.offset_m; 0 without it)
  if (!st && nt > 1) { Atomics.store(ctl, 1, moved ? 1 : 0); Atomics.add(ctl, 0, 1); Atomics.notify(ctl, 0); } if (!moved) T.push(0);
  for (const k of stages(moved)) { X.stage(k, 0); const b = performance.now(); T.push(b - a); a = b; }
  if (st) { const px = mem.buffer.slice(X.ptr(3), X.ptr(3) + W * H * 4); postMessage({ t: T, px, back }, back ? [px, back] : [px]); } else postMessage({ t: T, back }, back ? [back] : []);
};
