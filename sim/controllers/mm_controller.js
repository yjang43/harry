// Cat motion-matching controller (kim). Port of motion/matching.py + motion/gait.py + motion/ik.py.
// opts: { db: url, loader, scale, breathe: true, tailExpressive: true, rollingEntry: true }
// API (docs/runtime.md): createController(skeleton, opts?) -> { joints, ready, update(dt, input) -> {
//   rotations: Float32Array(J*4) xyzw local (in `joints` order), root: [x,y,z], rootYaw, arrived, tag_active, contacts } }
//
// Internals run at a fixed 30 Hz on the canonical adult cat skeleton stored in the database
// (outputs/motion/web/catmm.{json,bin}); the result is retargeted to the viewer's skeleton by bone
// direction alignment, with geometric scaling s = leg_target / leg_canonical (lengths x s, times x sqrt(s)),
// and a final paw IK on the viewer's skeleton so the feet plant on its own proportions.
//
// Data: MANN dog mocap (CC BY-NC 4.0) retargeted to cat + cat footfall timing (Galvez-Lopez 2011).

const DEFAULT_DB = new URL("../../assets/motion/catmm_z.json", import.meta.url).href;   // (kim 2026-11-23: catmm.json re-packed losslessly by runtime/tools/mmdb_pack.py, 18.9 -> 14.4 MB; bit-identical arrays)
const LN2 = Math.LN2;
const FPS = 30, DT = 1 / FPS;
const HB_TRIALS = 8;   // headbend: clearance trials per step (kim: bounded main-thread cost)

// ------------------------------------------------------------------ quaternion / vector helpers (xyzw)
const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const qinv = (q) => [-q[0], -q[1], -q[2], q[3]];
const qrot = (q, v) => {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
};
const qnorm = (q) => { const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]; };
const qexp = (r) => {
  const a = Math.hypot(r[0], r[1], r[2]), h = 0.5 * a;
  const k = a > 1e-9 ? Math.sin(h) / a : 0.5;
  return [r[0] * k, r[1] * k, r[2] * k, Math.cos(h)];
};
const qlog = (q) => {
  q = qnorm(q); if (q[3] < 0) q = [-q[0], -q[1], -q[2], -q[3]];
  const s = Math.hypot(q[0], q[1], q[2]), ang = 2 * Math.atan2(s, Math.min(1, Math.max(-1, q[3])));
  const k = s > 1e-9 ? ang / s : 2;
  return [q[0] * k, q[1] * k, q[2] * k];
};
const qyaw = (y) => [0, Math.sin(y / 2), 0, Math.cos(y / 2)];
const qslerp = (a, b, t) => {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (d < 0) { b = [-b[0], -b[1], -b[2], -b[3]]; d = -d; }
  if (d > 0.9995) return qnorm([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t]);
  const th = Math.acos(d), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
  return [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb, a[3] * wa + b[3] * wb];
};
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const WA_PITCH = 0, WA_ARCH = 3 * Math.PI / 180;   // walkarch: trunk pitch-up about the hips (off), spine arch per joint
const LU_EYE = 0.9, LU_TUCK = 0.02;   // loafup: loaf / sphinx eye height (x rest shoulder height, lift only), forepaw tuck (m ahead of the shoulder)
// ?legs=pouncepaws: PP_NECK neck pitch-up (rad) at the landing (0.6: tim's pounceland calibration, paw ahead of the nose 100 % on r2 and coco);
// PP_BACK the pounce lands this much shorter (m, canonical). ?legs=pounceland: the landing is shortened by the cat's own calibrated
// retarget.pounce_land_back (cat.json; r2 0.05, coco 0.18), PL_BACK only as the fallback for a cat without one
const PP_NECK = 0.6, PP_BACK = 0.07, PL_BACK = 0.14;
// ?legs=loafsink (kim 2026-11-27, sadie #51 "crouches, not lying"): loaf hold with the trunk sunk (hip/shoulder mid at LS_TRUNK x rest shoulder
// height), forepaws folded under the chest (LS_TUCK m behind the shoulder, LS_IN of the way to the midline), eyes lowered to LS_EYE x rest
// shoulder height (no lift), tail laid round the side (out to LS_HALF x rest shoulder height, then forward along the flank, turn radius LS_R x it)
const LS_TRUNK = 0.3, LS_TUCK = 0.01, LS_IN = 0.5, LS_EYE = 0.6, LS_HALF = 0.3, LS_R = 0.12;
// ?legs=loafsink,loafdeep (kim 2026-11-27, sadie #53: loafsink won slightly but "the paws still show under the chest, a hunched crouch"):
// a deeper sink (trunk mid at LD_TRUNK x rest shoulder height) and the forepaws folded fully under the chest (LD_TUCK x rest shoulder height
// behind the shoulder, LD_IN of the way to the midline); loafdeep alone does nothing
const LD_TRUNK = 0.2, LD_TUCK = 0.3, LD_IN = 0.85;
// ?legs=sitwrap (kim 2026-11-27, jason; sadie: "the tail sticks straight out in the sit"): the loafsink tail-wrap path in the sit hold, out to
// SW_HALF x rest shoulder height off the midline (round the haunches), starting at the first tail joint within SW_FLOOR m of the floor
// then the heading keeps turning past forward to SW_MAX rad (inward, across the fore paws) on an arc of radius SW_R x rest shoulder height
const SW_HALF = 0.4, SW_FLOOR = 0.05, SW_MAX = 2.6, SW_R = 0.5;
// ?legs=pivotclear (kim 2026-11-27, jason; coco HIDE crouch_watch pivoted toward the wand with its snout 6-7 cm into the sofa corner for ~60 s):
// a crouch / sit pivot step that would move this cat's own snout point (snoutPt) into a box taller than PC_H, padded PC_M, is not taken
const PC_H = 0.08, PC_M = 0.03;
const unit = (a) => { const n = len(a) || 1e-12; return [a[0] / n, a[1] / n, a[2] / n]; };
const swing = (a, b) => {
  a = unit(a); b = unit(b);
  const ax = cross(a, b), s = len(ax), c = dot(a, b);
  if (s < 1e-9) {
    if (c > 0) return [0, 0, 0, 1];
    let perp = cross(a, [1, 0, 0]); if (len(perp) < 1e-6) perp = cross(a, [0, 1, 0]);
    return qexp(scl(unit(perp), Math.PI));   // antiparallel: 180 deg about a perpendicular
  }
  return qexp(scl(ax, Math.atan2(s, c) / s));
};
const wrap = (a) => ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smoothstep = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const damping = (hl) => 4 * LN2 / (hl + 1e-5);
function decaySpring(x, v, hl, dt) {           // x, v arrays (in place)
  const y = damping(hl) / 2, e = Math.exp(-y * dt);
  for (let i = 0; i < x.length; i++) {
    const j1 = v[i] + x[i] * y;
    x[i] = e * (x[i] + j1 * dt); v[i] = e * (v[i] - j1 * y * dt);
  }
}

function fk(local, root, off, parents) {
  const J = parents.length, gp = new Array(J), gr = new Array(J);
  for (let j = 0; j < J; j++) {
    const p = parents[j];
    if (p < 0) { gr[j] = local[j]; gp[j] = root.slice(); }
    else { gr[j] = qmul(gr[p], local[j]); gp[j] = add(gp[p], qrot(gr[p], off[j])); }
  }
  return { gp, gr };
}

// Deterministic limb IK on [top, mid, low, paw] (motion/ik.py leg_solve): the low segment keeps its
// animated direction, rotated toward the top->target line only as far as reach requires; then an analytic
// 2-bone solve with an anatomical pole (hind knee forward, front elbow back). No iterations, no flips.
function twoBone(a, b, c, t, poleHint) {
  const lab = len(sub(b, a)), lcb = len(sub(c, b)), at = sub(t, a);
  const d = clamp(len(at), Math.abs(lab - lcb) + 1e-4, lab + lcb - 1e-4), atn = unit(at);
  const cosA = clamp((lab * lab + d * d - lcb * lcb) / (2 * lab * d), -1, 1);
  const pole = unit(sub(poleHint, scl(atn, dot(poleHint, atn))));
  return [add(a, add(scl(atn, lab * cosA), scl(pole, lab * Math.sqrt(1 - cosA * cosA)))), add(a, scl(atn, d))];
}
function legSolve(local, gp, gr, off, parents, chain, target, fwd, side) {
  const [a, b, c, d] = chain;
  const Lab = len(sub(gp[b], gp[a])), Lbc = len(sub(gp[c], gp[b])), Lcd = len(sub(gp[d], gp[c]));
  const toT = sub(target, gp[a]);
  let al = smoothstep((len(toT) / (Lab + Lbc + Lcd) - 0.8) / 0.2);
  const dAnim = scl(sub(gp[d], gp[c]), 1 / (Lcd || 1e-12)), dLine = unit(toT);
  const lowDir = (x) => unit(add(scl(dAnim, 1 - x), scl(dLine, x)));
  const lim = 0.985 * (Lab + Lbc), miss = (x) => len(sub(sub(target, scl(lowDir(x), Lcd)), gp[a])) > lim;
  if (miss(al)) { let lo = al, hi = 1; for (let i = 0; i < 10; i++) { const m = 0.5 * (lo + hi); if (miss(m)) lo = m; else hi = m; } al = hi; }
  const dcd = lowDir(al), cT = sub(target, scl(dcd, Lcd));
  const [nb, nc] = twoBone(gp[a], gp[b], gp[c], cT, scl(fwd, side));
  const ga = qmul(swing(sub(gp[b], gp[a]), sub(nb, gp[a])), gr[a]);
  const gb0 = qmul(ga, local[b]), gb = qmul(swing(qrot(gb0, off[c]), sub(nc, nb)), gb0);
  const gc0 = qmul(gb, local[c]), gc = qmul(swing(qrot(gc0, off[d]), dcd), gc0);
  local[a] = qmul(qinv(gr[parents[a]]), ga); local[b] = qmul(qinv(ga), gb); local[c] = qmul(qinv(gb), gc);
}
const SIDE = [-1, -1, 1, 1];
// woshort default 2026-11-23 (jason: sadie #18 woshort 3 / tie 1 / base 0; walk-off hind trail -15..-30 %): ?legs=-woshort opts out
// sitstep default 2026-11-23 (jason, sadie #25: 4 ties, no harm; walk -> sit both-hind-up ticks r2 10 -> 5.5, coco 8.5 -> 0.7): ?legs=-sitstep opts out
// nosedown default 2026-11-23 (jason, sadie #26: "the first time I've seen the cat really sniff the floor"): ?legs=-nosedown opts out
const WAND_LEGS = ["batpeak", "pounceaim", "pounceland", "pouncepaws"];   // the QA #59 play package's legs, on while the wand is (setWandMode)
const LEG_DEFAULTS = ["hindlow", "reach", "wiggle", "freach", "batfront", "dropcap", "undip", "dgfreeze", "woshort", "sitstep", "nosedown", "sitpause", "headyawcap", "batlatch", "swayrel", "pounceclear", "clearvert", "sitwrap", "loafsink", "loafdeep", "stillground"];   // (hycrate: QA #133 is Harry-only, so it is on through harry_v18's cat.json retarget.legs, not here; jason flip scope 2026-12-19)   // dgfreeze default 2026-11-23 (jason: blind A 1/1/9 tie, skating -32..-45 %, jerk flat)   // ?legs= toggles on by default (see Core: opts.legs)
const TAIL_DROOP = 4 * Math.PI / 180;   // rad per joint, relative-tail skeletons (retarget)
const TAIL_HUG = 0.03;     // m (canonical), max tail height past the 2nd joint when sitting/lying (>= floor clamp)
const REPEAT_S = 15, REPEAT_COST = 1.5;   // s, feature-space cost (see search)
const UNDIP_HEAD = 0.06;  // m (canonical), undipwalk: min head height over the shoulders on the walk-off
const WOSHORT = 0.7;
const WORELOCK = 0.06;
const WOTURN_RATE = 1.6;   // woturn: rad/s cap on the character yaw during a walk-off start-turn (~90 deg/s)   // worelock: hind lock re-step distance on a walk-off (m, canonical; default 0.12)     // woshort: hind duty factor on a walk-off (opt-in)
const CROUCH_CAP = 0.03;
const TALL_CAP = 0.01;
const SITPAUSE_S = 0.55;   // sitpause: stillness before a sit / lie entry (s)
const CAT_LIFT = 12, CAT_LIFT_W = 10, CAT_HIND = 0.035;   // catstance: front lift deg (stand / walk), hind paw target forward (canonical m, constant)
const NOSE_Y = 0.04, NOSE_FWD = 0.1, NOSE_HEAD = 35;   // nosedown: head target height / reach (canonical m), extra head pitch (deg)     // tallwalk: max gait reach crouch at the hips (m)   // m, max gait reach crouch (hips; shoulders may go this much lower again)
// rolling entry (walk -> sit / lie without a dog-style stop): enter clips that start from a stand
const ROLL_CLIPS = new Set(["sit_down", "lie_loaf", "lie_sphinx"]);
const ACT_STATE = { bat_sit: 1, pin: 0, sit: 1, loaf: 2, sphinx: 2, stretch: 0, groom: 1, crouch_watch: 0, pounce_wiggle: 0, sniff: 0, head_bunt: 0, bat: 1, sleep_curl: 2, sleep_side: 2 };   // posture class for tail/breath layers   // per paw [LF, RF, LH, RH]: pole = side * body forward

// ------------------------------------------------------------------ database
async function loadDb(url, loader) {
  const getJson = loader?.json ?? (async (u) => (await fetch(u)).json());
  const getBin = loader?.bin ?? (async (u) => (await fetch(u)).arrayBuffer());
  const hdr = await getJson(url);
  if (hdr.format !== "harry-mmdb") throw new Error(`${url}: not a harry-mmdb file`);
  let buf = await getBin(new URL(hdr.bin, url).href);
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] === 0x1f && head[1] === 0x8b) {             // gzip (unless the server already decoded it)
    buf = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  const A = {};
  for (const a of hdr.arrays) {
    const n = a.shape.reduce((x, y) => x * y, 1);
    const T = { f32: Float32Array, i16q: Int16Array, i16s: Int16Array, u8: Uint8Array, i32: Int32Array, q3p: Uint32Array }[a.dtype];
    if (!a.shuf) { A[a.name] = new T(buf, a.offset, n); continue; }
    // runtime/tools/mmdb_pack.py (lossless): byte planes -> elements, then undo the per-column delta / xor along frames
    const w = a.shuf, src = new Uint8Array(buf, a.offset, n * w), dst = new Uint8Array(n * w);
    for (let b = 0; b < w; b++) { const o = b * n; for (let e = 0; e < n; e++) dst[e * w + b] = src[o + e]; }
    const C = a.shape.length > 1 ? n / a.shape[0] : 1;
    if (a.filt === "xordelta") { const u = new Uint32Array(dst.buffer); for (let e = C; e < n; e++) u[e] = (u[e] ^ u[e - C]) >>> 0; }
    else if (a.filt === "delta") { const v = new T(dst.buffer); for (let e = C; e < n; e++) v[e] = v[e] + v[e - C]; }   // (typed-array stores wrap like the encoder)
    A[a.name] = new T(dst.buffer, 0, n);
  }
  const M = hdr.frames, D = hdr.feature_dim;
  const feat = new Float32Array(M * D);
  for (let i = 0; i < M; i++) for (let d = 0; d < D; d++) feat[i * D + d] = A.feat[i * D + d] * hdr.feat_dequant[d];
  const SJ = hdr.stored_joints.length;
  const local = new Float32Array(M * SJ * 4);
  if (hdr.arrays.find((a) => a.name === "local").dtype === "q3p") {   // smallest-three, 3 x 10 bit (export_db_web.py)
    const R2 = Math.SQRT1_2, sc = (2 * R2) / 1023, P = A.local;
    for (let e = 0; e < P.length; e++) {
      const u = P[e], k = u >>> 30, a = ((u >>> 20) & 1023) * sc - R2, b = ((u >>> 10) & 1023) * sc - R2, c = (u & 1023) * sc - R2;
      const m = Math.sqrt(Math.max(0, 1 - a * a - b * b - c * c)), o = e * 4;
      const q = k === 0 ? [m, a, b, c] : k === 1 ? [a, m, b, c] : k === 2 ? [a, b, m, c] : [a, b, c, m];
      const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
      local[o] = q[0] / n; local[o + 1] = q[1] / n; local[o + 2] = q[2] / n; local[o + 3] = q[3] / n;
    }
  } else {
    for (let i = 0; i < local.length; i += 4) {
      const x = A.local[i] / 32767, y = A.local[i + 1] / 32767, z = A.local[i + 2] / 32767, w = A.local[i + 3] / 32767;
      const n = Math.hypot(x, y, z, w) || 1;
      local[i] = x / n; local[i + 1] = y / n; local[i + 2] = z / n; local[i + 3] = w / n;
    }
  }
  const rest = hdr.rest_positions, parents = hdr.parents;
  const off = rest.map((r, j) => (parents[j] < 0 ? r.slice() : sub(r, rest[parents[j]])));
  // future (lookahead) state and per-frame next index
  return { hdr, M, D, feat, local, SJ, stored: hdr.stored_joints, A, rest, parents, off };
}

// stand_clean mask: standing-state, near-still (< 0.1 m/s) DB frames whose canonical pose reads as a stalk / sniff, by the
// real r2 stand (Lab4D: shoulders 0.99 x rest, spine -9 deg, back hump 0.7 cm, head 6.5 cm above the shoulders): shoulders
// < 88% of the rest's, spine pitched > 15 deg nose-down, back hump > 2 cm above the pelvis-chest chord, or the head below
// the shoulders. One FK per such frame, once (~35k frames)
// stillground v2 masks (kim 2026-12-23 evening): air = a STAND-labelled frame with no paw contact (in this DB that is exactly the stand
// frames with a paw lifted off the floor: all 566 stand frames whose lowest paw is > 3 cm up by FK are 0000, none has a flag set);
// airSoon = an air frame within the next AIR_LOOK frames of the same clip (one search interval: what a landing plays before the next search)
const AIR_LOOK = 10;
function airMasks(db) {
  const A = db.A, M = db.M, air = new Uint8Array(M), soon = new Uint8Array(M);
  for (let i = 0; i < M; i++) air[i] = A.state[i] === 0 && !(A.contacts[i * 4] || A.contacts[i * 4 + 1] || A.contacts[i * 4 + 2] || A.contacts[i * 4 + 3]) ? 1 : 0;
  let d = Infinity;
  for (let i = M - 1; i >= 0; i--) { if (A.last[i]) d = Infinity; d = air[i] ? 0 : d + 1; soon[i] = d <= AIR_LOOK ? 1 : 0; }
  return { air, soon };
}

function standLowMask(db, core, anySpeed = false) {   // anySpeed (nosniff): walking frames too
  const A = db.A, J = db.parents.length, par = db.parents, off = db.off, R = db.rest, names = db.hdr.joints, ix = (n) => names.indexOf(n);
  const SH = [ix("fl_shoulder"), ix("fr_shoulder")], HEAD = ix("head"), CH = ix("chest"), PAWS = db.hdr.paws, SP = [1, 2, 3, 4, 5];
  const sh0 = (R[SH[0]][1] + R[SH[1]][1]) / 2 - Math.min(...PAWS.map((p) => R[p][1]));
  const out = new Uint8Array(db.M), G = new Array(J), P = new Array(J);
  for (let i = 0; i < db.M; i++) {
    if (A.state[i] !== 0 || (!anySpeed && Math.hypot(A.sim_vel[i * 3], A.sim_vel[i * 3 + 2]) > 0.1)) continue;
    for (let j = 0; j < J; j++) { const L = core.dbLocal(i, j); if (par[j] < 0) { G[j] = L; P[j] = [A.pel_pos[i * 3], A.pel_pos[i * 3 + 1], A.pel_pos[i * 3 + 2]]; } else { G[j] = qmul(G[par[j]], L); P[j] = add(P[par[j]], qrot(G[par[j]], off[j])); } }
    const y0 = Math.min(...PAWS.map((p) => P[p][1])), sh = (P[SH[0]][1] + P[SH[1]][1]) / 2 - y0, d = sub(P[CH], P[0]);
    const spine = Math.atan2(d[1], Math.hypot(d[0], d[2])), dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] || 1;
    let hump = -1; for (const j of SP) { const q = sub(P[j], P[0]), t = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / dd; hump = Math.max(hump, P[j][1] - (P[0][1] + d[1] * t)); }
    if (sh < 0.88 * sh0 || spine < -15 * Math.PI / 180 || hump > 0.02 || P[HEAD][1] - y0 < sh) out[i] = 1;
  }
  return out;
}

// MM search block bounds: per BLK consecutive DB frames, the min / max of every feature dim (valid frames only) and the set of
// future states present (bit mask)
const BLK = 16;
function blockBoxes(db) {
  const { M, D } = db, F = db.feat, A = db.A, nb = Math.ceil(M / BLK);
  const lo = new Float32Array(nb * D).fill(Infinity), hi = new Float32Array(nb * D).fill(-Infinity), states = new Uint8Array(nb);
  for (let i = 0; i < M; i++) { if (!A.valid[i]) continue; const b = (i / BLK) | 0, ob = b * D, o = i * D; states[b] |= 1 << A.future_state[i];
    for (let d = 0; d < D; d++) { const v = F[o + d]; if (v < lo[ob + d]) lo[ob + d] = v; if (v > hi[ob + d]) hi[ob + d] = v; } }
  return { lo, hi, states };
}

// ------------------------------------------------------------------ gait layer (motion/gait.py)
// catstride (see Footfall.step): cat walk cadence anchor (r2 dense v02 / v00: 0.89 strides/s at ~0.125 m/s canonical), cap, hind print shift (m, canonical)
// highswing (see Footfall.step): walk swing lift multiplier
const HS_LIFT = +(typeof location !== "undefined" ? new URLSearchParams(location.search).get("hs_lift") ?? 1.8 : (typeof process !== "undefined" ? process.env.HS_LIFT ?? 1.8 : 1.8));
// realsit (see updateAction): delay into the hold (s), crossfade (s), search penalty on MANN clips (feature-space squared distance)
const RS_DELAY = 0.4, RS_FADE = 0.8, RS_PEN = 1e6;
// stopsearch (see step): native clip speed (canonical m/s) counted as still walking
const STOP_NAT = 0.12;
// headyawcap (see headYawCap): max clip head facing off the body while walking (deg)
const HYC_DEG = +(typeof location !== "undefined" ? new URLSearchParams(location.search).get("hyc_deg") ?? 30 : (globalThis.process?.env?.HYC_DEG ?? 30));
const HYC_SOFT = 0.3, HYC_RATE = 4 * Math.PI / 180;   // (HYC_RATE: max face yaw change per step in the sit pause)
// ?legs=hycrate (kim 2026-12-19, sadie #128 "the face smears": a walk clip switch, D1_059 -> D1_047z_mirror, swung the head -36 -> +38 deg in 0.3 s,
// ~250 deg/s, showing the dark side of the face as a smear): a per-step limit on the face yaw while WALKING, at ?hyc_rate deg/s. Its own state
// (hycWalkLast, cleared while the cap is off so a walk starts from the head); the sit pause's limiter and its hycLast are unchanged (jason: flip scope)
const HYCW_RATE = (+(typeof location !== "undefined" ? new URLSearchParams(location.search).get("hyc_rate") ?? 90 : 90) || 90) * Math.PI / 180 / 30;
// noex013 (see step): clips kept off the search
const EX_CLIPS = /^mann\/D1_ex03_KAN02_013(_mirror)?$/;
const CS_F0 = 0.89, CS_U0 = 0.125, CS_FMAX = 1.6, CS_SHIFT = 0.04;
const U_MIN = 0.15, U_MAX = 0.9, LIFT = [0.05, 0.05, 0.045, 0.045];   // swing lift (m, canonical): +1 cm so footfalls read at reel scale (sadie)
function catWalkParams(u) {
  u = clamp(u, U_MIN, U_MAX);
  const F = 1.898 * u ** 0.628, ud = Math.min(u, 0.72);
  const St = 0.347 * ud ** -0.72, Sw = 0.183 * ud ** -0.391;
  return { F, D: St / (St + Sw), lam: 0.17 + (0.25 - 0.17) * clamp((u - 0.2) / 0.5, 0, 1) };
}
// Half-bound gallop from Muybridge plate 719 (motion/gait.py): hinds paired, fores staggered, duty 0.27.
// F: allometric prior (Heglund, Taylor & McMahon 1974; ~3.6 Hz at 2.2 m/s for 4.4 kg), duty 0.30 -> 0.26.
const GALLOP_OFFS = [0.71, 0.79, 0.0, 0.04], GALLOP_LIFT = [0.06, 0.06, 0.05, 0.05];
const GALLOP_ON = 1.15, GALLOP_OFF = 0.95, gallopFreq = (u) => 3.6 * (Math.max(u, 0.5) / 2.2) ** 0.14;
const gallopDuty = (u) => clamp(0.30 - 0.02 * (u - 1.0), 0.24, 0.30);
class Footfall {
  constructor(paws, legs) { this.paws = paws; this.legs = legs; this.active = false; this.phase = 0; this.u = 0;
    this.prints = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]; this.from = this.prints.map((p) => p.slice()); this.stance = [true, true, true, true]; this.land = [null, null, null, null]; this.gal = 0; this.galTarget = 0; this.params = { F: 1, D: 0.7, gallop: 0, phase: 0 }; }
  reset(gp, now) { this.prints = this.paws.map((p, k) => (now?.[k] ? [now[k][0], 0, now[k][2]] : [gp[p][0], 0, gp[p][2]])); this.from = this.prints.map((p) => p.slice()); this.stance = [true, true, true, true]; this.land = [null, null, null, null]; this.phase = 0; this.active = true; }
  step(dt, vel, gp, pivot, yawRate, now) {
    const ahead = (neutral, t) => {        // neutral point after t s of moving at vel while turning
      const a = yawRate * t, c = Math.cos(a), s_ = Math.sin(a), r = sub(neutral, pivot);
      const rel = [c * r[0] + s_ * r[2], 0, -s_ * r[0] + c * r[2]], h = 0.5 * a;
      const v = [Math.cos(h) * vel[0] + Math.sin(h) * vel[2], 0, -Math.sin(h) * vel[0] + Math.cos(h) * vel[2]];
      return add(add(pivot, rel), scl(v, t * lead));
    };
    const u = Math.hypot(vel[0], vel[2]);
    // ?legs=woahead (kim 2026-11-23, tim woe3): on a walk-off the speed ramps ~0.1 -> 0.45 m/s through the first stances, so prints
    // placed for the current speed fall behind the hip (hind trail 15-19 cm vs settled p95 12): lead them for the requested speed
    // (half way to the requested speed, at most 2x: the full requested speed, up to 3x, landed hind paws 19-21 cm ahead of the hip vs 14)
    const lead = this.leadU > u ? Math.min(2, (u + 0.5 * (this.leadU - u)) / Math.max(u, 0.05)) : 1;
    this.u += (u - this.u) * (1 - Math.exp(-dt / 0.15));
    const w = catWalkParams(this.u);
    if (this.u > GALLOP_ON) this.galTarget = 1; else if (this.u < GALLOP_OFF) this.galTarget = 0;
    // ?legs=catstride (kim 2026-11-23, docs/cat_walk.md test #1, sadie "hind legs trail behind in a low lunge"): r2's dense walk lifts
    // step at 0.89 strides/s at 0.10-0.15 m/s (canonical) where the prior gives 0.58, so the live hind paw swept 0.54-0.82 leg lengths
    // per step vs the real cat's ~0.2: walk cadence follows the cat (0.89 x (u / 0.125)^0.5, damian: stride ~ v^0.5), capped at
    // CS_FMAX x the prior (damian: no "sewing machine")
    const wF = this.catStride ? Math.min(CS_FMAX * w.F, Math.max(w.F, CS_F0 * (this.u / CS_U0) ** 0.5)) : w.F;
    const F = (1 - smoothstep(this.gal)) * wF + smoothstep(this.gal) * gallopFreq(this.u);
    this.gal += clamp(this.galTarget - this.gal, -F * dt, F * dt);          // ~one stride to switch
    const b = smoothstep(this.gal);
    const D = (1 - b) * w.D + b * gallopDuty(this.u);
    const wOffs = [w.lam, 0.5 + w.lam, 0, 0.5];
    const offs = wOffs.map((o, k) => (1 - b) * o + b * GALLOP_OFFS[k]);
    // ?legs=highswing (kim 2026-11-23, sadie #33 "the feet barely lift, so the steps look like a shuffle rather than lift-and-place"):
    // through the live cage the rendered paw bottom lifted 1.1-3 cm of the bone's 3-4.5 cm (the paw's binding / toe-down pitch in
    // swing); the walk's swing lift x HS_LIFT so the rendered paw clears the floor like a cat's lift-and-place
    const lift = LIFT.map((l, k) => (1 - b) * l * (this.highSwing ? HS_LIFT : 1) + b * GALLOP_LIFT[k]);
    // start mid-stance (kim 2026-11-20, tim's proxy t 18.9 "dragging hind leg"): from phase 0 the LH paw began a FULL stance at the
    // spot it stood on, ~1.35 s at creep speed, and trailed a whole stance length (22 cm, leg 97% straight) behind the hip
    // before its first swing. At D/2 the planted paws are mid-stance and the first hind lifts within half a stance. Creep only
    // (this.creep = stalk tag): on every walk start it cost brain_loop skating ~+0.6 pt; the drag shows where the body lowers
    // (?legs=walkoffstart, kim 2026-11-23: the same mid-stance start on the turn-first pet walk-off: tim's browser log has the hind
    // paws 14-18 cm behind the hips (settled walk p95 12) and a 0.39-0.41 m fore-hind span while the gait blends in and the speed
    // ramps 0.3 -> 0.45 m/s: sadie's "sprawl / stretch as it leaves")
    if (!this.active) { this.reset(gp, now); this.phase = this.creep || this.midStart ? 0.5 * D : 0; }
    this.phase = (this.phase + F * dt) % 1;
    // ?legs=reach (kim 2026-11-20, jason: "smeared hind leg on the forward swing"): the hind stance is shorter (duty x reachR at
    // walk, gallop untouched), centred on the same mid-stance phase, so the prints sit closer around the hip and the leg lands /
    // lifts off short of full stretch (the walk reached 92-100% of the leg; the own-leg clamp share tracked it). The speed-derived
    // hip drop follows the shorter hind half-stance (params.Dh)
    const Dh = D * (1 - (1 - (this.reachR ?? 1)) * (1 - b));
    // ?legs=freach (kim 2026-11-20, jason: "forelegs reaching far forward and low, nearly flat; reads as a crawl"): the same for the
    // forelegs. The walk's fore half-stance set the front drop (shoulders 17 -> 13 cm from 0.3 to 0.8 m/s, foreleg 45-68 deg off
    // vertical in swing, 97-100% straight); a shorter fore stance lowers both
    const Df = D * (1 - (1 - (this.reachFR ?? 1)) * (1 - b));
    const targets = [], stance = [];
    for (let k = 0; k < 4; k++) {
      const top = this.legs[this.paws[k]][0];
      const neutral = [gp[top][0], 0, gp[top][2]];
      // (catstride: the hind stance is centred CS_SHIFT ahead of the hip, along the travel, as in r2's walks (+0.13..+0.22 leg lengths
      // vs ~0 live); the walk part only, faded in with speed; a print never moves once planted, so no skating cost)
      if (this.catStride && k >= 2 && u > 1e-3) { const sh = CS_SHIFT * (1 - b) * clamp(u / 0.15, 0, 1) / u; neutral[0] += vel[0] * sh; neutral[2] += vel[2] * sh; }
      const Dk = k >= 2 ? Dh : Df, St = Dk / F, Sw = (1 - Dk) / F;
      const p = ((this.phase - offs[k] - 0.5 * (D - Dk)) % 1 + 1) % 1;
      const st = p < Dk;
      if (st) {
        if (!this.stance[k]) { const fp = this.land[k] ? this.land[k].slice() : ahead(neutral, St / 2 - p / F); fp[1] = 0; this.prints[k] = fp; this.land[k] = null; }
        targets.push(this.prints[k].slice());
      } else {
        if (this.stance[k]) { this.from[k] = this.prints[k].slice(); this.land[k] = null; }   // lift-off: no stale landing spot (a swing
        // cut short when the gait faded kept one, and the next swing dived to it at s = 0.85: a 30 cm one-frame paw jump)
        const s = (p - Dk) / (1 - Dk), ttd = (1 - s) * Sw;
        let nxt = ahead(neutral, ttd + St / 2); nxt[1] = 0;
        if (s >= 0.85) { if (!this.land[k]) this.land[k] = nxt.slice(); nxt = this.land[k]; }   // frozen landing spot
        const w = smoothstep((s - 0.08) / 0.77);
        const t = add(scl(this.from[k], 1 - w), scl(nxt, w));
        t[1] = lift[k] * Math.max(0, Math.sin(Math.PI * s)) ** 0.6;
        targets.push(t);
      }
      stance.push(st); this.stance[k] = st;
    }
    this.params = { F, D, Dh, Df, gallop: b, phase: this.phase };
    return { targets, stance };
  }
}

// ------------------------------------------------------------------ core controller (canonical space)
class Core {
  constructor(db, opts = {}) {
    this.db = db; const h = db.hdr;
    // opts.strike (jason 2026-11-19, ?strike=1, opt-in until the blind strike kit + sadie): retuned procedural strike layers:
    // a bat with a short anticipation and a DOWNWARD arc onto the toy, a low pounce arc, a visible wiggle (hip sway)
    this.strike = !!opts.strike;
    // opts.legs / ?legs=hindlow,norise,creep,sway (kim 2026-11-20, jason after tim's kit6: 0e6652d's four play-leg changes, each
    // opt-in until it passes the proxy kit alone). Defaults: LEG_DEFAULTS; "-name" turns a default off (?legs=-hindlow = pre-0e6652d).
    // Kit results (tim, decisions.md 2026-11-20 10:30): hindlow default ON (bats 16/16, paw-on-back gone); norise / creep stay off.
    // reach default ON too (jason: proxy walk blind 11-0, skating gate passed); freach (LOCOMOTE only) opt-in pending the walk strip
    // wiggle default ON (jason: tim's wiggle kit with hindlow, named 13/15, stalk false alarms 0/16, paw-on-back 2 clips)
    // freach default ON (LOCOMOTE only; jason: blind walk pairs proxy 6-0, splat 4-0)
    // batfront default ON (jason: proxy bats 8/9 as default, paw in front of the face 9/10 vs ~3; splat breakage 7/18 = default's 7/18)
    // dropcap default ON (jason: render-only; tim's st_* logs: bat-start chest dives 9/42 -> 2/42, 1-frame jumps 5-6 -> <= 1.2 cm; brain_loop equal or better, coco bit-identical)
    //   hindlow  the hunting crouches' low-hock / knee-down hind pose (DB poses crouch_hl, pounce_crouch_hl)
    //   norise   creep -> crouch / wiggle / bat keeps the stalk lowering until the action starts (no stand-height rise)
    //   creep    a creep from a stand starts the gait mid-stance (no full-length first hind stance)
    //   sway     the wiggle's rump sway about the shoulders (otherwise strike-only)
    //   reach    shorter hind stance at walk, not the stalk (duty x 0.8 / ?reach_r, centred): lands / lifts off short of full leg stretch, less hip drop
    //   freach   the same for the forelegs (duty x 0.8 / ?freach_r): less front drop, foreleg nearer vertical (jason: "reads as a crawl")
    //   batpeak  default bat: apex 4 cm outward (clear of the chest) and held ~0.13 s before the strike (jason: legs read via pose / timing)
    //   batfront the default bat's apex in front of the face and outward (it sat behind the head), aimed on the target skeleton
    //   headcap  play: the face pitches at most 27 deg down toward a floor toy (eyes cover the rest; jason / jack "faceless head")
    //   stalkturn stalk creeps: heading goal <= 120 deg/s and the speed fades in as it lines up (contorted stalk turns)
    //   startturn setting off from rest > 50 deg off the heading: the same ramp, turn first then go (always on for a brain
    //            turn_first request, i.e. the pet walk-off "bolt"; as a general default it raised idle skating 8-20%, 5 seeds)
    //   undip    stalk: the frame's nose-down spine pitch beyond 8 deg (&undip_deg=) is rotated out and a head below the shoulders lifted (pose-only)
    //   wiggle   the richer wiggle (alternating 3.5 cm hind treading, +-5.5 cm rump shift onto the planted side, strike tail twitch)
    { const q = typeof location !== "undefined" ? new URLSearchParams(location.search) : null, L = opts.legs ?? q?.get("legs") ?? "";
      // (kim 2026-11-23, jason: per-cat leg options) cat.json retarget.legs ("-sitpause", ...) applies after the defaults and before ?legs=
      this.legOpt = new Set(LEG_DEFAULTS); this.legUser = new Map(); for (const x of `${opts.retarget?.legs ?? ""},${L}`.split(",").map((y) => y.trim()).filter(Boolean)) { if (x[0] === "-") { this.legOpt.delete(x.slice(1)); this.legUser.set(x.slice(1), false); } else { this.legOpt.add(x); this.legUser.set(x, true); } } this.reachR = +(opts.reachR ?? q?.get("reach_r") ?? 0.8) || 0.8; this.reachFR = +(opts.reachFR ?? q?.get("freach_r") ?? 0.8) || 0.8; const ud = opts.undipDeg ?? q?.get("undip_deg"); this.undipDeg = ud != null && ud !== "" ? +ud : null; this.mmBound = (opts.mmBound ?? q?.get("mm_bound")) !== "0" && opts.mmBound !== false; }
    this.simHL = opts.simHalflife ?? [0.3, 0.25];
    this.lockHold = opts.lockHold ?? true; this.relockSwing = opts.relockSwing ?? true;
    // stand_clean (opt-in; retarget.stand_clean or opts.standClean; jason 2026-11-19, blind review: "the stand looks like a stalk
    // or sniff, head low, back humped"): a still standing request skips DB frames whose canonical pose is low / nose-down /
    // humped (29% of the MANN dog's near-still standing frames, spread over its idle clips; the first ~4 s after a stop
    // landed on D1_061: shoulders 0.152 m vs 0.174 settled, spine -17 deg, hump 2.4 cm)
    // true = skip such frames; a number = a soft search cost added to them instead (a hard skip raised wander root jerk +15%)
    const sc_ = opts.standClean ?? opts.retarget?.stand_clean;
    this.standClean = !!sc_; this.lookPitchMin = opts.retarget?.look_pitch_min != null ? +opts.retarget.look_pitch_min * Math.PI / 180 : null; this.standCleanCost = typeof sc_ === "number" ? sc_ : Infinity;
    this.contactMatch = opts.contactMatch ?? 0;       // search cost per paw whose contact differs from the current frame            // see footIk: locked paws hold through the gait blend; relock = swing   // desired-trajectory spring halflives (position, yaw), s
    this.nTransitions = 0;                            // MM search jumps (stats)
    // layers another module may own: breathing, and the expressive part of the tail (idle sway, flicks).
    // With tailExpressive=false the tail keeps its gait/state carriage, the sit/lie wrap and the turn lag.
    // retarget.tail_relax_pitch (deg below horizontal, relaxed stand base; default -10 = 10 deg above, the old carriage;
    // walking keeps its 15 deg lift relative to it). tim's v4e diagnosis: the raised base folded r2's tail over the rump
    this.tailRelaxOff = (+(opts.retarget?.tail_relax_pitch ?? -10)) + 10;
    // retarget.tail_posture_blend (jason, after the D review: D's walk was the best tail, but sit / crouch read as a stub):
    // tail_relax_pitch / tail_root_scale / tail_extra_bend / tail_base_align apply in proportion to the stand weight only
    this.tailPostureBlend = !!opts.retarget?.tail_posture_blend; this.tailStandW = 1;
    this.tailCrouchStill = !!opts.retarget?.tail_crouch_still;   // (tim 2026-12-19, QA #148: see the tail crouch weight)
    this.tailCrouchWiggle = !!opts.retarget?.tail_crouch_wiggle;   // (kim 2026-12-20, jason backlog: the low crouch tail also through pounce_wiggle; opt-in, needs tail_crouch_still)
    this.breatheOn = opts.breathe ?? true; this.tailExpressive = opts.tailExpressive ?? true;
    // preferClips (RegExp string) biases search toward matching DB clips: their cost x preferFactor (< 1), and/or
    // a flat preferPenalty (feature-space squared distance) on all other clips
    // Default from the DB header (`prefer`, written by export_db_web.py: real-cat video clips over dog mocap);
    // opts override, opts.preferClips = "" or preferPenalty = 0 disables.
    this.clipNames = db.hdr?.clip_names ?? null; this.preferMask = null; this.blkBox = blockBoxes(db);   // search block bounds, built once here (perf.md: lazily it cost the first search ~10 ms)
    const prefClips = opts.preferClips ?? db.hdr?.prefer?.clips ?? null;
    this.preferPenalty = opts.preferPenalty ?? db.hdr?.prefer?.penalty ?? 0;
    this.preferFactor = opts.preferFactor ?? db.hdr?.prefer?.factor ?? 1;
    if (prefClips && (this.preferPenalty > 0 || this.preferFactor < 1) && this.clipNames) {
      const re = new RegExp(prefClips); this.preferMask = this.clipNames.map((n) => re.test(n));
      if (!this.preferMask.some(Boolean)) this.preferMask = null;
    }
    // per-clip speed bands (DB header speed_bands {clip regex: [lo, hi]} canonical m/s; damian): a banded clip is only
    // searchable while the requested speed is inside its band, so its preference only breaks ties at speeds it was
    // recorded at (the 0.10 m/s real-cat walk played at 0.25 m/s skated 17-20%)
    this.bandOf = null;
    const sb = opts.speedBands ?? db.hdr?.speed_bands ?? null;
    if (sb && this.clipNames) {
      const rx = Object.entries(sb).map(([k, v]) => [new RegExp(k), v]);
      this.bandOf = this.clipNames.map((n) => (rx.find(([r]) => r.test(n)) ?? [null, null])[1]);
      if (!this.bandOf.some(Boolean)) this.bandOf = null;
    }
    this.J = h.parents.length; this.parents = h.parents; this.off = db.off; this.rest = db.rest;
    this.paws = h.paws; this.legs = {}; for (const k in h.legs) this.legs[+k] = h.legs[k];
    this.tail = h.tail; this.states = h.states; this.G = h.groups;
    this.storedIdx = new Int32Array(this.J).fill(-1); db.stored.forEach((j, k) => { this.storedIdx[j] = k; });
    this.locoMean = {}; for (const k in h.loco_mean) this.locoMean[+k] = h.loco_mean[k];
    this.legLen = this.paws.map((p) => { const c = this.legs[p]; return [0, 1, 2].reduce((s, i) => s + len(sub(this.rest[c[i + 1]], this.rest[c[i]])), 0); });
    const v0 = sub(this.rest[32], this.rest[16]); this.restHeadPitch = Math.atan2(v0[1], Math.hypot(v0[0], v0[2]));
    // pick a standing, still, all-feet-down start frame
    const A = db.A; let start = 0;
    for (let i = 0, best = 1e9; i < db.M; i++) {
      if (!A.valid[i] || A.state[i] !== 0) continue;
      const sp = Math.hypot(A.sim_vel[i * 3], A.sim_vel[i * 3 + 2]);
      const allc = A.contacts[i * 4] && A.contacts[i * 4 + 1] && A.contacts[i * 4 + 2] && A.contacts[i * 4 + 3];
      if (sp < 0.03 && allc && Math.abs(i - db.M / 2) < best) { best = Math.abs(i - db.M / 2); start = i; }
    }
    this.i = start; this.frame = 0; this.t = 0;
    this.sim = { pos: [0, 0, 0], vel: [0, 0, 0], acc: [0, 0, 0], yaw: 0, angvel: 0 };
    this.charPos = [0, 0, 0]; this.charYaw = 0;
    this.offRot = new Float64Array(this.J * 3); this.offAng = new Float64Array(this.J * 3);
    this.offPel = new Float64Array(3); this.offPelV = new Float64Array(3);
    this.stateW = [1, 0, 0];
    this.lastPlayed = new Float32Array(db.M).fill(-1e9);
    this.restFwdPaw = Math.max(0.15, 0.5 * (db.rest[10][2] + db.rest[14][2]) - db.rest[0][2]);   // pelvis -> forepaws (canonical)
    this.locks = [null, null, null, null]; this.lockW = [0, 0, 0, 0];
    this.tailAng = new Float64Array(14); this.tailVel = new Float64Array(14);
    this.gait = new Footfall(this.paws, this.legs); this.stance = [true, true, true, true];
    this.drop = 0; this.dropV = 0; this.pitchDrop = 0; this.pitchDropV = 0;
    this.style = {};   // (old dog->cat neck-lowering offset removed: the neck carriage sets head height now)
    // authored action overrides (motion/actions.py), blended over the MM pose with stepping paws
    this.actions = h.actions ?? {}; this.actPoses = h.action_poses ?? {}; this.transitions = h.transitions ?? {};
    // strike (docs/motion.md "Real-cat strike reference"): the bat is a SITTING forward-down tap + drag-back, the pounce a
    // lunge-pin (no flight); both built on the DB's sit / crouch specs
    if (this.strike && this.actions.sit && this.actions.crouch_watch) {
      this.actions = { ...this.actions, bat_sit: { ...this.actions.sit, tap_s: 0.5 }, pin: { ...this.actions.crouch_watch, pin: true } };
    }
    // retarget.db_override {action_poses, transitions} (per asset, cat.json): entries replace the DB header's, e.g. coco keeps
    // the pre-2026-11-19 sit family (its retarget never folds the hind legs; the new taller sit read worse there; jason)
    const dbo = opts.retarget?.db_override;
    if (dbo) { this.actPoses = { ...this.actPoses, ...(dbo.action_poses ?? {}) }; this.transitions = { ...this.transitions, ...(dbo.transitions ?? {}) }; }
    if (this.legOpt.has("hindlow")) for (const k of ["crouch", "pounce_crouch"]) if (this.actPoses[k + "_hl"]) this.actPoses = { ...this.actPoses, [k]: this.actPoses[k + "_hl"] };
    this.actPhase = null;
    this.action = null; this.actW = 0; this.actT = 0; this.actReq = null; this.actDir = 0;
    this.actFrom = null; this.lastPaws = null; this.blendTargets = null;
    // interaction (held / drop / land): poses from the DB header, springs for the dangling legs
    this.inter = null; this.interW = 0; this.interT = 0; this.interFrom = null; this.fallT = 0; this.fallDur = 0;
    this.dangle = new Float64Array(8); this.dangleV = new Float64Array(8);   // [LH pitch, LH roll, RH pitch, RH roll, LF.., RF..]
    this.squirmT = -1; this.prevVy = 0;
    // jumps: support height (canonical m) of the surface the cat stands on, and the active jump
    this.supportY = 0; this.jump = null; this.jumpDone = null;
    // JIT warm-up (kim 2026-11-21, docs/perf.md): V8 deoptimises search() a few times in the first ~20 s (OSR exits, missing type
    // feedback on rarely taken branches), turning single searches into 40-65 ms frames. 24 throwaway searches here (3 states x near /
    // mid / far queries, both in-place-turn branches) take that hit at load. search() reads state only (qTurn is restored), so the
    // motion is unchanged (brain_loop bit-identical); &mm_warm=0 skips it
    if (opts.mmWarm !== false && (typeof location === "undefined" || new URLSearchParams(location.search).get("mm_warm") !== "0")) {
      const D = db.D, qT = this.qTurn; let x = 12345;
      for (let k = 0; k < 24; k++) { x = (x * 1103515245 + 12345) >>> 0; const j = x % db.M, amp = [0, 0.5, 2][k % 3], q = new Float32Array(D);
        for (let d = 0; d < D; d++) { x = (x * 1103515245 + 12345) >>> 0; q[d] = db.feat[j * D + d] + amp * (x / 4294967296 - 0.5); }
        this.qTurn = k % 2 ? 1 : 0; this.search(q, (k >> 1) % 3); }
      this.qTurn = qT; }
  }
  dbLocal(i, j) { const k = this.storedIdx[j]; if (k < 0) return [0, 0, 0, 1]; const o = (i * this.db.SJ + k) * 4, L = this.db.local; return [L[o], L[o + 1], L[o + 2], L[o + 3]]; }
  angVel(i, j) {     // finite difference in the parent frame (as database.py)
    const A = this.db.A, n = A.last[i] ? i : i + 1, p = i > 0 && !A.last[i - 1] ? i - 1 : i;
    if (n === p) return [0, 0, 0];
    return scl(qlog(qmul(this.dbLocal(n, j), qinv(this.dbLocal(p, j)))), FPS / (n - p));
  }
  pelVel(i) { const A = this.db.A, n = A.last[i] ? i : i + 1, p = i > 0 && !A.last[i - 1] ? i - 1 : i;
    if (n === p) return [0, 0, 0]; return [0, 1, 2].map((d) => (A.pel_pos[n * 3 + d] - A.pel_pos[p * 3 + d]) * FPS / (n - p)); }

  // start-turn side pick: the head and chest points (lastBody) rotated about the root from charYaw to `goal` going `dir`
  // (+1 / -1), in 0.15 rad steps; counts samples inside a scene collider (padded 5 cm) that reaches below that point
  sweepHits(dir, goal) {
    const B = this.lastBody, O = this.obsC; if (!B || !O?.length) return 0;
    const c = this.charPos, T = 2 * Math.PI, span = ((dir * (goal - this.charYaw)) % T + T) % T, R = 0.05; let n = 0;
    for (const q of [B[2], B[3]]) {
      const rx = q[0] - c[0], rz = q[2] - c[2];
      for (let a = 0.15; a <= span; a += 0.15) {
        const cs = Math.cos(dir * a), sn = Math.sin(dir * a), x = c[0] + rx * cs + rz * sn, z = c[2] + rz * cs - rx * sn;
        for (const o of O) if (o.min[1] < q[1] && x > o.min[0] - R && x < o.max[0] + R && z > o.min[2] - R && z < o.max[2] + R) n++;
      }
    }
    return n;
  }

  simStep(s, dvel, dyaw, dt) {
    let y = damping(this.simHL[0]) / 2, e = Math.exp(-y * dt);
    const pos = [], vel = [], acc = [];
    for (let d = 0; d < 3; d++) {
      const j0 = s.vel[d] - dvel[d], j1 = s.acc[d] + j0 * y;
      pos[d] = e * ((-j1) / (y * y) + (-j0 - j1 * dt) / y) + j1 / (y * y) + j0 / y + dvel[d] * dt + s.pos[d];
      vel[d] = e * (j0 + j1 * dt) + dvel[d]; acc[d] = e * (s.acc[d] - j1 * y * dt);
    }
    y = damping(this.simHL[1]) / 2; e = Math.exp(-y * dt);
    const j0 = wrap(s.yaw - dyaw), j1 = s.angvel + j0 * y;
    return { pos, vel, acc, yaw: e * (j0 + j1 * dt) + dyaw, angvel: e * (s.angvel - j1 * y * dt) };
  }

  query(dvel, dyaw, stateIdx) {
    const { db, G } = this, D = db.D, h = db.hdr, A = db.A;
    const nxt = A.last[this.i] ? this.i : this.i + 1;
    const q = new Float32Array(D); for (let d = 0; d < D; d++) q[d] = db.feat[nxt * D + d];
    let s = this.sim, tPrev = 0; const iy = qyaw(-this.charYaw); let k = 0;
    for (const f of h.traj_frames) {
      s = this.simStep(s, dvel, dyaw, (f - tPrev) / FPS); tPrev = f;
      const dd = qrot(iy, sub(s.pos, this.charPos)), a = s.yaw - this.charYaw;
      const tp = G.traj_pos[0] + 2 * k, td = G.traj_dir[0] + 2 * k;
      q[tp] = (dd[0] - h.mean[tp]) / h.scale[tp]; q[tp + 1] = (dd[2] - h.mean[tp + 1]) / h.scale[tp + 1];
      q[td] = (Math.sin(a) - h.mean[td]) / h.scale[td]; q[td + 1] = (Math.cos(a) - h.mean[td + 1]) / h.scale[td + 1];
      k++;
    }
    this.qTurn = Math.abs(wrap(s.yaw - this.charYaw));               // heading change over the trajectory horizon (rad)
    for (let j = 0; j < 3; j++) { const d = G.state[0] + j; q[d] = ((j === stateIdx ? 1 : 0) - h.mean[d]) / h.scale[d]; }
    return q;
  }

  search(q, stateIdx) {
    const { db } = this, A = db.A, D = db.D, F = db.feat;
    const c = A.clip[this.i], fr = A.frame[this.i];
    // posture guard (damian): a standing request never lands on a frame whose pelvis is below 60% of the DB's standing
    // height (some MANN clips label a dog lying down as standing: a walking cat dropped to 0.08 m)
    if (this.standPelMin == null) { const hs = []; for (let i = 0; i < db.M; i += 7) if (A.valid[i] && A.state[i] === 0) hs.push(A.pel_pos[i * 3 + 1]);
      hs.sort((a, b) => a - b); this.standPelMin = 0.6 * (hs[hs.length >> 1] ?? 0); }
    if (this.standClean && !this.standLow) this.standLow = standLowMask(db, this);
    const exOn = !!this.exMask && (this.reqSpeed ?? 0) > 0.02;   // (noex013: walking requests only)
    let still = this.standClean && stateIdx === 0 && (this.reqSpeed ?? 0) < 0.1;   // (not during in-place turns: below)
    // ?legs=nosniff (kim 2026-11-23, sadie's walk-off sprawl; tim's browser proxy: right after the stand-up the turn-first walk-off
    // lands on the MANN dog's sniff walks D1_ex03 / ex05 / ex06, head to the floor, hinds trailing; undipwalk's pose fix did not hold
    // through the blends): while turn_first is set, sniff-like standing / walking frames (standLowMask at any speed) are not searched
    const noSniff = this.legOpt.has("nosniff") && (this.turnFirst || this.walkOff) && !this.stalk && stateIdx === 0;
    if (noSniff && !this.sniffLow) this.sniffLow = standLowMask(db, this, true);
    // ?legs=stillground (kim 2026-12-23, jason; tommy's light soak: Harry hovered 6.7 cm up, legs tucked, 7-14 s after SIT_WATCH -> stand): a still
    // standing request (< 0.1 m/s) never lands on a frame with no paw on the floor. After a sit exit the stand search ping-ponged between
    // video/r2v01_s1 frames 54-60 and their mirror (labelled stand, a falling-into-sit crouch, contacts 0000, pelvis 0.16-0.19 > the 60 % guard)
    // (v2, same evening: tommy's roomB_v43 seed 4 still hovered t714-720, root 0.17, paws 5.5-8 cm up. The search landed on video/r2v05_s0
    // frame 239 / 240 (+ mirror: one paw flag still set, so allowed) and the CONTINUATION then played 241-248, the same no-contact
    // falling-into-sit crouch; the next search jumped back to 239 of the other side, for 6 s. Now any still request also skips frames
    // that reach an air frame within AIR_LOOK frames (airSoon), and step() re-searches at once before playing into one (airNext))
    const airStill = this.legOpt.has("stillground") && (this.reqSpeed ?? 0) < 0.1;
    const AM = airStill ? (this.airM ??= airMasks(db)) : null;
    let best = -1, bestCost = Infinity;
    // (or a pending facing error > 0.5 rad: during an action's exit, e.g. standing up out of a sit to turn, the query's yaw is
    // held, so qTurn reads ~0 while the cat is about to turn; turn_probe: sit -> 180 deg opened on the lifted c00 stand)
    const facingErr = this.desiredYaw == null ? 0 : Math.abs(wrap(this.desiredYaw - this.charYaw));
    const inPlaceTurn = this.noVideoTurns !== false && Math.max(this.qTurn ?? 0, facingErr) > 0.5 && (this.reqSpeed ?? 0) < 0.15;
    if (Math.max(this.qTurn ?? 0, facingErr) > 0.5) still = false;   // in-place turns need the MANN turn frames (turn_probe 22/24 with the mask)
    // block bound (kim 2026-11-21, docs/perf.md): DB frames in blocks of BLK with a per-dim feature box; a block whose box lower bound
    // (same summation order, times the smallest cost factor; every additive term is >= 0) already exceeds bestCost holds no frame
    // that could win (selection is strict <), so it is skipped: the result is bit-identical. &mm_bound=0 = the plain scan
    // seed (bit-identical too): S = the true cost of the best frame in the block with the smallest lower bound, an upper bound on the
    // final best; blocks / candidates are pruned only when strictly above S (with a 1e-9 margin), so the first index at the minimum
    // cost, the plain scan's pick, is never pruned
    const BB = this.mmBound !== false ? (this.blkBox ??= blockBoxes(db)) : null, fMin = this.preferMask ? Math.min(1, this.preferFactor) : 1, sBit = 1 << stateIdx;
    let LB = null, S = Infinity;
    const evalI = (i, lim) => {   // the plain scan's per-frame cost (Infinity = filtered); the D loop breaks once cost >= lim
      if (!A.valid[i] || A.future_state[i] !== stateIdx) return Infinity;
      if (stateIdx === 0 && A.pel_pos[i * 3 + 1] < this.standPelMin) return Infinity;
      if (airStill && ((stateIdx === 0 && !(A.contacts[i * 4] || A.contacts[i * 4 + 1] || A.contacts[i * 4 + 2] || A.contacts[i * 4 + 3])) || AM.soon[i])) return Infinity;
      const lowC = still && this.standLow[i] ? this.standCleanCost : 0; if (lowC === Infinity) return Infinity;
      if (noSniff && this.sniffLow[i]) return Infinity;
      if (exOn && this.exMask[A.clip[i]]) return Infinity;
      if (A.clip[i] === c && Math.abs(A.frame[i] - fr) < 20) return Infinity;
      if (this.bandOf && !this.rsPref) { const b = this.bandOf[A.clip[i]]; if (b && (this.reqSpeed < b[0] || this.reqSpeed > b[1])) return Infinity; }
      const pref = this.preferMask ? this.preferMask[A.clip[i]] : false, f = pref ? this.preferFactor : 1;
      if (pref && inPlaceTurn && !this.rsPref) return Infinity;
      const rec = this.t - this.lastPlayed[i] < REPEAT_S ? REPEAT_COST : 0;
      let cm = 0; if (this.contactMatch > 0) { const cc = this.i * 4, ci = i * 4; for (let k = 0; k < 4; k++) if (A.contacts[cc + k] !== A.contacts[ci + k]) cm += this.contactMatch; }
      let cost = (this.preferMask && !pref ? this.preferPenalty : 0) + rec + cm + lowC + (this.rsPref && !this.realMask[A.clip[i]] ? RS_PEN : 0); const o = i * D, l = lim / f;
      for (let d = 0; d < D; d++) { const e = F[o + d] - q[d]; cost += e * e; if (cost >= l) break; }
      return cost * f;
    };
    if (BB) { const nb = BB.states.length; LB = this.lbBuf && this.lbBuf.length === nb ? this.lbBuf : (this.lbBuf = new Float64Array(nb)); let bMin = -1;
      for (let b = 0; b < nb; b++) { if (!(BB.states[b] & sBit)) { LB[b] = Infinity; continue; } let lb = 0; const ob = b * D;
        for (let d = 0; d < D; d++) { const lo = BB.lo[ob + d], hi = BB.hi[ob + d], qd = q[d], e = qd < lo ? lo - qd : qd > hi ? qd - hi : 0; lb += e * e; }
        LB[b] = lb * fMin; if (bMin < 0 || LB[b] < LB[bMin]) bMin = b; }
      if (bMin >= 0) for (let i = bMin * BLK; i < Math.min(db.M, bMin * BLK + BLK); i++) { const x = evalI(i, Infinity); if (x < S) S = x; }
      S *= 1 + 1e-9; }
    for (let i = 0; i < db.M; i++) {
      if (LB && i % BLK === 0) { const lb = LB[i / BLK]; if (lb > bestCost || lb > S) { i += BLK - 1; continue; } }
      if (!A.valid[i] || A.future_state[i] !== stateIdx) continue;
      if (stateIdx === 0 && A.pel_pos[i * 3 + 1] < this.standPelMin) continue;
      if (airStill && ((stateIdx === 0 && !(A.contacts[i * 4] || A.contacts[i * 4 + 1] || A.contacts[i * 4 + 2] || A.contacts[i * 4 + 3])) || AM.soon[i])) continue;
      const lowC = still && this.standLow[i] ? this.standCleanCost : 0; if (lowC === Infinity) continue;
      if (noSniff && this.sniffLow[i]) continue;
      if (exOn && this.exMask[A.clip[i]]) continue;
      if (A.clip[i] === c && Math.abs(A.frame[i] - fr) < 20) continue;
      if (this.bandOf && !this.rsPref) { const b = this.bandOf[A.clip[i]]; if (b && (this.reqSpeed < b[0] || this.reqSpeed > b[1])) continue; }
      // preference: preferred clips' cost is scaled by preferFactor (relative: wins only when it nearly fits),
      // all other clips pay a flat preferPenalty
      const pref = this.preferMask ? this.preferMask[A.clip[i]] : false, f = pref ? this.preferFactor : 1;
      // in-place turns (slow request, > 0.5 rad heading change over the horizon: a 180 deg stand turn opens at ~0.76) never open on a video-lifted clip: they
      // hold no real turns, and the preference bias made a lifted stand (a dive, then a hop) win the turn's first 0.3-0.4 s (tim)
      if (pref && inPlaceTurn && !this.rsPref) continue;
      // anti-repeat: frames played within the last REPEAT_S seconds cost more to jump back into (a short clip re-entered
      // every few seconds reads as a loop; damian pass 4)
      const rec = this.t - this.lastPlayed[i] < REPEAT_S ? REPEAT_COST : 0;
      // contact match (damian): candidates whose 4-paw contact pattern differs from the current frame's pay
      // contactMatch per differing paw, so jumps land in the same stance phase (~40% of the remaining slides follow jumps)
      let cm = 0; if (this.contactMatch > 0) { const cc = this.i * 4, ci = i * 4; for (let k = 0; k < 4; k++) if (A.contacts[cc + k] !== A.contacts[ci + k]) cm += this.contactMatch; }
      let cost = (this.preferMask && !pref ? this.preferPenalty : 0) + rec + cm + lowC + (this.rsPref && !this.realMask[A.clip[i]] ? RS_PEN : 0); const o = i * D, lim = bestCost / f, limS = S / f;
      for (let d = 0; d < D; d++) { const e = F[o + d] - q[d]; cost += e * e; if (cost >= lim || cost > limS) break; }
      cost *= f;
      if (cost < bestCost) { bestCost = cost; best = i; }
    }
    if (best < 0) {   // no frame heads into the requested state: fall back to any valid frame
      for (let i = 0; i < db.M; i++) { if (!A.valid[i]) continue; let cost = 0; const o = i * D;
        for (let d = 0; d < D; d++) { const e = F[o + d] - q[d]; cost += e * e; if (cost >= bestCost) break; }
        if (cost < bestCost) { bestCost = cost; best = i; } }
    }
    return [best, bestCost];
  }

  transition(dst, src = this.i) {     // src = the frame that would have been shown instead
    this.nTransitions++; this.sinceTr = 0;
    for (let j = 0; j < this.J; j++) {
      const o = j * 3, cur = qmul(qexp([this.offRot[o], this.offRot[o + 1], this.offRot[o + 2]]), this.dbLocal(src, j));
      const r = qlog(qmul(cur, qinv(this.dbLocal(dst, j))));
      const a = sub(this.angVel(src, j), this.angVel(dst, j));
      for (let d = 0; d < 3; d++) { this.offRot[o + d] = r[d]; this.offAng[o + d] += a[d]; }
    }
    const A = this.db.A, pv = sub(this.pelVel(src), this.pelVel(dst));
    for (let d = 0; d < 3; d++) { this.offPel[d] += A.pel_pos[src * 3 + d] - A.pel_pos[dst * 3 + d]; this.offPelV[d] += pv[d]; }
    this.i = dst;
  }

  step(dvel, dyaw, stateIdx) {
    const yawStep0 = this.charYaw;   // (sitpause v4: the pause's yaw cap covers every yaw write in this step)
    const dt = DT, A = this.db.A, D = this.db.D;
    this.reqSpeed = Math.hypot(dvel[0], dvel[2]);   // (canonical m/s, before actions zero it: the speed bands)
    const wantYaw = dyaw;
    if (this.action || this.inter) { dvel = [0, 0, 0]; dyaw = this.jump ? this.jump.yaw : this.sim.yaw; }  // stay put during actions / interaction
    // play: pivot in place toward the toy while crouched / sitting (no stand-up): start when > 30 deg off, stop at 8 deg,
    // <= 110 deg/s (was 40 deg / 70 deg/s: a 90 deg toy move took ~0.86 s to get within 30 deg; damian's follow gate is
    // 0.8 s); the paws re-step in actionPose (a diagonal pair at a time while pivoting)
    if (this.toy && !this.inter && (["crouch_watch", "pounce_wiggle", "bat"].includes(this.action) || (this.strike && this.action === "bat_sit")) && this.actPhase === "hold") {
      const e = wrap(Math.atan2(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]) - this.charYaw);
      // (kim 2026-11-19, sadie "weathervane" / the toy through the back at 42.8 s): start only once the toy has been > 30 deg off
      // for 0.3 s (at once past ~70 deg), never onto a toy under the chest (< 0.18 m from the body: the head tracks it there)
      const td = Math.hypot(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]);
      this.pivOff = Math.abs(e) > (this.strike && this.action === "bat_sit" ? 0.35 : 0.52) ? (this.pivOff ?? 0) + dt : 0;
      // (strike: in gather + bat the heading is held only with the toy within ~30 deg; further off, turn to face it at once:
      // tim's kit batted at a toy behind the body)
      // (strike bat_sit, jason: square up before the swat: the seated cat shuffles round to face the toy once it is > 20 deg off
      // for 0.15 s; the tap waits until it is squared (actionPose))
      const sitSq = this.strike && this.action === "bat_sit";
      if (!this.pivoting && td > 0.18 && (sitSq ? Math.abs(e) > 0.35 && this.pivOff > 0.15 || Math.abs(e) > 1.2 :
        !this.noPivot && !(this.swInRun && this.legOpt.has("swatknock")) && (this.gatherPivot ? Math.abs(e) > 0.14 : (this.pivOff > 0.3 || Math.abs(e) > 1.2)))) this.pivoting = true;
      if (Math.abs(e) < 0.14) this.pivoting = false;
      // angular velocity ramps (<= 9 rad/s^2) and brakes to the target (v^2 = 2 a e) instead of bang-bang at the cap,
      // which spiked the root jerk (the root swings on an arc about the pivot)
      // (pivotclear) stop asking for the pivot once the snout would reach a box within the braking turn (v^2 / 2a at 9 rad/s^2, + 3 deg):
      // the normal ramp then brakes it (an instant stop doubled coco's root jerk p95)
      if (this.obsPC && this.snoutOff && this.pivoting) {
        const v = this.pivV ?? 0, d = Math.sign(e) * (v * v / 18 + 0.05 + Math.abs(v) * dt), c = Math.cos(d), sn = Math.sin(d), o = this.snoutOff, cp = this.charPos;
        const inB = (x, z) => this.obsPC.some((b) => b.max[1] > this.pcH && x > b.min[0] - this.pcM && x < b.max[0] + this.pcM && z > b.min[2] - this.pcM && z < b.max[2] + this.pcM);
        if (inB(cp[0] + o[0] * c + o[1] * sn, cp[2] + o[1] * c - o[0] * sn) && !inB(cp[0] + o[0], cp[2] + o[1])) { this.pivoting = false; this.pcBlocks = (this.pcBlocks ?? 0) + 1; }
      }
      const vT = this.pivoting ? Math.sign(e) * Math.min(1.92, Math.sqrt(2 * 9 * Math.max(0, Math.abs(e) - 0.05))) : 0;
      this.pivV = (this.pivV ?? 0) + clamp(vT - (this.pivV ?? 0), -9 * dt, 9 * dt);
      if (this.pivoting || Math.abs(this.pivV) > 1e-3) { this.charYaw = wrap(this.charYaw + this.pivV * dt); this.sim.yaw = this.charYaw; dyaw = this.charYaw; }
    } else if (this.turnFirst && this.obsC && !this.inter && this.action && (this.actPhase === "exit" || this.actPhase === "post") && this.reqSpeed > 1e-6) {
      // (kim 2026-11-22, tim's pet8 coco) a walk-off from a sit with the head over a scene box (the slippers in front of it) turns
      // while it stands up instead of after: the sit exit + post held the head over the slipper ~1.4 s before the start-turn latch
      // (which needs the action over). Only when the head is over a box at the start of the rise; the side with fewer head / chest
      // hits (the long way only when it halves them); same braked ramp as the play pivot. (Brain turn_first only: idle / wand runs never reach this.)
      const e0 = wrap(wantYaw - this.charYaw);
      if (this.upPiv == null) {   // decided once per stand-up (reset on any tick outside it: back-to-back actions re-check; jack)
        const H = this.lastBody?.[3], R = 0.05, over = H && this.obsC.some((o) => o.min[1] < H[1] && H[0] > o.min[0] - R && H[0] < o.max[0] + R && H[2] > o.min[2] - R && H[2] < o.max[2] + R);
        const sh = Math.sign(e0) || 1;
        this.upPiv = over && Math.abs(e0) > 0.3 ? (2 * this.sweepHits(-sh, wantYaw) <= this.sweepHits(sh, wantYaw) - 1 ? -sh : sh) : 0;   // (the long way only if it halves the hits)
        this.upPivDir = this.upPiv; this.upPivDone = !this.upPiv;   // (the start-turn latch keeps this side: no reversal after crossing +-pi)
      }
      if (this.upPiv && (!this.upPivDone || Math.abs(this.pivV ?? 0) > 1e-3)) {
        let e = e0; if (Math.sign(e) !== this.upPiv && Math.abs(e) > 0.05) e += this.upPiv * 2 * Math.PI;
        if (Math.abs(e) < 0.1) this.upPivDone = true;
        // braked to a stop (jack: no snap from ~1 rad/s when lined up); full speed in the exit too (tim pet9: the head dips during the rise)
        const vT = this.upPivDone ? 0 : Math.sign(e) * Math.min(1.92, Math.sqrt(2 * 9 * Math.max(0, Math.abs(e) - 0.05)));
        this.pivV = (this.pivV ?? 0) + clamp(vT - (this.pivV ?? 0), -9 * dt, 9 * dt);
        this.charYaw = wrap(this.charYaw + this.pivV * dt); this.sim.yaw = this.charYaw; dyaw = this.charYaw;
      }
    } else { this.pivoting = false; this.pivV = 0; this.upPiv = null; }
    // turning in place: ramp the yaw goal at <= 120 deg/s so the stepping layer can keep the paws planted
    // ?legs=stalkturn (kim 2026-11-20, jason / tim's W3 proxy kit: contorted bodies in 7/14 stalk clips): a creep that starts far off
    // its heading turned at up to ~400 deg/s with the forepaws planted, and the chest dived to 2-4 cm (r2; crouch 12 cm). While stalking
    // the heading goal ramps at <= 120 deg/s as in a turn in place, and the creep speed fades in as it lines up (0 beyond ~72 deg off)
    // ?legs=startturn (kim 2026-11-21, sadie pet2/pet4 "sprawled legs as it bolts" on the annoyed walk-off): setting off from
    // (near) rest more than ~50 deg off the walk heading jumped the yaw goal at once, and the search picked a turning run clip
    // (up to ~750 deg/s, 3 paws off the floor, pelvis 22 -> 14 cm). Latched until lined up (< 17 deg): the same ramp as stalkturn,
    // so it turns in place first (MANN turn frames) and the walk speed fades in as it comes round
    const go = !this.action && !this.inter && !this.jump && len(dvel) > 1e-6;
    // ?legs=woturn (kim 2026-11-23, sadie #18 / #19: "the head swings round first and the spine bends into a U before the legs step
    // round"; at gentle petting turn_first is never set, so the walk-off from a sit / lie turned while walking): startturn also on a
    // walk-off from rest (a walk starting within 1.5 s of a sit / lie action ending), not as a general default (idle skating)
    const woTurn = this.legOpt.has("woturn") && (this.walkOff || this.t - (this.restEndT ?? -1e9) < 1.5);
    this.woTurnCap = woTurn;
    if ((this.legOpt.has("startturn") || this.turnFirst || woTurn) && !this.stalk && go) {
      const off = Math.abs(wrap(dyaw - this.charYaw));
      if (!this.startTurn && off > 0.87 && Math.hypot(this.sim.vel[0], this.sim.vel[2]) < 0.15) {
        this.startTurn = true;
        // (jason, tim's pet5 coco: the turn swept the head into a 9 cm slipper at its feet, and the body push-out then splayed the
        // first stride) turn the way whose head / chest sweep stays clear of the scene colliders, the long way round if need be
        const sh = Math.sign(wrap(dyaw - this.charYaw)) || 1, hs = this.sweepHits(sh, dyaw), hl = hs ? this.sweepHits(-sh, dyaw) : 0;
        this.startTurnDir = this.upPivDir || (hs && 2 * hl <= hs - 1 ? -sh : sh);   // (the long way only when it halves the hits; a stand-up pivot's side carries over)
      }
      this.upPivDir = 0;
      if (this.startTurn && off < 0.3) { this.startTurn = false; this.startEase = 0; }   // lined up: ease into the walk (below)
    } else if (!go) { this.startTurn = false; this.startEase = null; }
    // (jason, pet5: the first stride after the turn was still long and splayed) the first 0.8 s after a start-turn lines up
    // walk at half the requested speed, ramping to full, so the walk starts from short strides
    // ?legs=walkoffease (kim 2026-11-23, tim's 5 browser runs: the walk-off fling peaks in the first ~0.5 s after the gait saturates,
    // as the speed reaches ~0.45 m/s, whatever clip plays; the trail settles ~0.5 s later): the turn-first walk-off holds 60 % speed
    // for 0.5 s, then eases to full over 1.5 s
    // walk-off from rest (kim 2026-11-23, tim's diag: at gentle petting the SOCIAL bout ends on its own, turn_first stays false, and the
    // same fling happens on any "sit exit -> walk at 0.45 m/s"): a walk that starts within 1.5 s of a sit / lie action ending counts as a
    // walk-off for 2.5 s; nosniff and walkoffease fire on it as well as on turn_first
    { const restNow = !!this.action && (ACT_STATE[this.action] ?? 0) >= 1;
      if (this.wasRest && !this.action) this.restEndT = this.t; this.wasRest = restNow;
      if (go && !this.wasGo && this.t - (this.restEndT ?? -1e9) < 1.5) this.fromRestUntil = this.t + 2.5; this.wasGo = go;
      this.walkOff = !!this.turnFirst || this.t < (this.fromRestUntil ?? -1e9); }
    if (this.legOpt.has("walkoffease") && this.walkOff && !this.stalk && go) { this.woT = (this.woT ?? 0) + dt; dvel = scl(dvel, 0.6 + 0.4 * smoothstep(clamp((this.woT - 0.5) / 1.5, 0, 1))); }
    else if (!go) this.woT = 0;
    if (go && this.startEase != null && !this.startTurn) {
      this.startEase += dt; dvel = scl(dvel, 0.5 + 0.5 * smoothstep(clamp(this.startEase / 0.8, 0, 1)));
      if (this.startEase >= 0.8) this.startEase = null;
    }
    const stT = go && (this.legOpt.has("stalkturn") && this.stalk || !!this.startTurn);
    if (stT) {
      const off = Math.abs(wrap(dyaw - this.charYaw)), cur = this.yawGoal ?? this.charYaw, m = 2.1 * dt;
      let e = wrap(dyaw - cur);
      if (this.startTurn && !this.stalk && this.startTurnDir && Math.sign(e) !== this.startTurnDir && Math.abs(e) > 0.05) e += this.startTurnDir * 2 * Math.PI;   // the chosen side
      this.yawGoal = wrap(cur + clamp(e, -m, m)); dyaw = this.yawGoal;
      // (startarc: a start-turn keeps >= 35% of the walk speed, so it comes round on a slow arc rather than in place)
      dvel = scl(dvel, Math.max(clamp((Math.cos(off) - 0.3) / 0.7, 0, 1), this.startTurn && !this.stalk && this.legOpt.has("startarc") ? 0.35 : 0));
    } else if (this.yawGoal == null || len(dvel) > 1e-6 || this.action || this.inter || this.jump) this.yawGoal = dyaw;
    else { const e = wrap(dyaw - this.yawGoal), m = 2.1 * dt; this.yawGoal = wrap(this.yawGoal + clamp(e, -m, m)); dyaw = this.yawGoal; }
    this.sim = this.simStep(this.sim, dvel, dyaw, dt);
    const nxt = this.i + 1, end = !!A.last[this.i];
    // no periodic re-search while an action blends out (post): the frozen paw spots and the blend assume the MM pose that
    // was playing; a switch there moved the body up to ~25 cm off the planted paws (stretched legs, paw snaps)
    // posture drift (kim 2026-11-19, brain_loop): a STAND request whose clip runs on into its own sit / lie-down (MANN dog clips
    // D1_031 / D1_059) dropped the pelvis 0.22 -> 0.02 m over ~0.4 s, because between searches (every 10 frames, none in post)
    // the clip just plays on. Search at once, and switch, when the next frame leaves the standing state or falls below the
    // standing-height guard; post included (a sit-down is worse than the paw re-step a switch there costs)
    const drift = !end && stateIdx === 0 && (A.state[nxt] !== 0 || (this.standPelMin != null && A.pel_pos[nxt * 3 + 1] < this.standPelMin));
    // (stillground v2) a still request whose clip would play on into an air frame searches at once and may not continue
    const airNext = !end && !drift && this.legOpt.has("stillground") && (this.reqSpeed ?? 0) < 0.1 && (this.airM ??= airMasks(this.db)).air[nxt] === 1;
    // ?legs=noex013 (kim 2026-11-23, jason): MANN D1_ex03_KAN02_013 (+ mirror), a dog exploring and looking around, is off every search:
    // it carried the 85-90 deg look-back (sadie #37), the ~5 Hz stop wobble, the head whip into the sit pause and #47's rearing stop-walk.
    // A clip already playing into it is re-searched at once
    if (this.legOpt.has("noex013") && !this.exMask && this.clipNames) this.exMask = this.clipNames.map((n) => EX_CLIPS.test(n));
    const exNext = !end && !!this.exMask && (this.reqSpeed ?? 0) > 0.02 && this.exMask[A.clip[nxt]];   // (locomotion only: idle stands keep it)
    // ?legs=stopsearch (kim 2026-11-23, tim realsit2: after a stop MM kept playing the walk clip D1_ex03_KAN02_013 ~0.8 s; the root crept
    // 5 cm and swayed +-2 cm at ~5 Hz, the clip's gait fighting the held character): with ~nothing requested, a next frame still
    // travelling > STOP_NAT m/s (native) searches at once (at most every 0.15 s) instead of waiting for the 10-frame cadence
    const stopS = this.legOpt.has("stopsearch") && !end && !drift && stateIdx === 0 && (this.reqSpeed ?? 0) < 0.02 && !this.action
      && Math.hypot(A.sim_vel[nxt * 3], A.sim_vel[nxt * 3 + 2]) > STOP_NAT && this.t - (this.stopSearchT ?? -1e9) > 0.15;
    if (stopS) this.stopSearchT = this.t;
    // ?legs=realhold (kim 2026-11-23, video -> motion for the user's clips; docs/motion.md v02 split: a 5 s real clip was re-entered ~2.5x/s
    // and each inertial blend slid the planted paws, ~20 pt of its 28 % skating): inside a real (non-MANN) clip the periodic re-search
    // waits 20 frames after entering it, and leaving it needs a candidate at < 0.6 x the continuation's cost (MANN: 0.8)
    // PARKED (same day): worse on every gate with 4 real clips (wand jerk +15 %, viewer +18 %, more blow-ups); speed bands + posture QC fixed it instead
    this.sinceTr = (this.sinceTr ?? 0) + 1;
    const RH = this.legOpt.has("realhold") && this.clipNames && !end && !drift
      && !((this.realMask ??= this.clipNames.map((n) => !/^mann\//.test(n)))[A.clip[this.i]] === false);
    if (end || drift || airNext || stopS || exNext || (this.frame % 10 === 0 && this.actPhase !== "post" && !(RH && this.sinceTr < 20))) {
      const q = this.query(dvel, dyaw, stateIdx);
      const [best, cost] = this.search(q, stateIdx);
      let cur = Infinity;
      if (!end && !drift && !airNext && !exNext && A.future_state[nxt] === stateIdx) { cur = this.rsPref && !this.realMask?.[A.clip[nxt]] ? RS_PEN : 0; for (let d = 0; d < D; d++) { const e = this.db.feat[nxt * D + d] - q[d]; cur += e * e; } }
      if (end || (best !== nxt && cost < cur * (RH ? 0.6 : 0.8))) this.transition(best, end ? this.i : nxt);
      else this.i = nxt;
    } else this.i = nxt;
    decaySpring(this.offRot, this.offAng, 0.12, dt);
    decaySpring(this.offPel, this.offPelV, 0.12, dt);
    const i = this.i, vl = [A.sim_vel[i * 3], A.sim_vel[i * 3 + 1], A.sim_vel[i * 3 + 2]];
    // a jump owns the reference point too (jumpStep moves it along the arc): left unfrozen, the MM follow-and-clamp pulled
    // it back to 12 cm from the take-off spot, so the flight went straight up and the 0.2-0.5 m of travel snapped in on
    // landing (tim: the sofa hop read as a teleport)
    const frozen = !!this.action || !!this.inter, pos0 = this.charPos.slice();
    if (frozen) {                // an action / interaction owns the body: the reference point must not drift
      if (this.roll) this.rollStep(dt);
      this.sim.pos = this.charPos.slice(); this.sim.vel = [0, 0, 0]; this.sim.acc = [0, 0, 0];
      this.sim.yaw = this.charYaw; this.sim.angvel = 0;
    } else {
    this.charPos = add(this.charPos, scl(qrot(qyaw(this.charYaw), vl), dt));
    const yaw0 = this.charYaw;
    this.charYaw += A.sim_angvel[i] * dt;
    const a = 1 - Math.exp(-dt * LN2 / 0.15);
    this.charPos = add(this.charPos, scl(sub(this.sim.pos, this.charPos), a));
    this.charYaw += wrap(this.sim.yaw - this.charYaw) * a;
    // (woturn, kim 2026-11-23: the start-turn's yaw goal ramps at 120 deg/s, but the turning clip's own angular velocity swung the
    // body round at ~280 deg/s (the U, the rear swinging out): on a walk-off start-turn the character's yaw rate is capped too)
    // (sitpause v4, tim cocositpause: the pause's turn-to-face ran at ~200 deg/s for its last 0.3 s and smeared the head; the same cap)
    if (this.woTurnCap && this.startTurn) { const m2 = WOTURN_RATE * dt, d2 = wrap(this.charYaw - yaw0); if (Math.abs(d2) > m2) this.charYaw = yaw0 + Math.sign(d2) * m2; }
    if (this.pausePlant) { const m2 = WOTURN_RATE * dt, d2 = wrap(this.charYaw - yawStep0); if (Math.abs(d2) > m2) { this.charYaw = yawStep0 + Math.sign(d2) * m2; this.sim.yaw = this.charYaw; } }
    const dp = sub(this.charPos, this.sim.pos), dl = len(dp);
    if (dl > 0.12) this.charPos = add(this.sim.pos, scl(dp, 0.12 / dl));
    }
    // locomotion speed for the pose layers (gait weight, head carriage, tail, breathing), low-passed: an action freezes
    // sim.vel to 0 in one frame, which used to switch the gait layer (stride widening, footfall targets, crouch) and the
    // walking head carriage off in a single frame at every sit / loaf entry. While frozen, the character's own travel
    // (e.g. a rolling entry) counts.
    const uNow = frozen ? Math.hypot(this.charPos[0] - pos0[0], this.charPos[2] - pos0[2]) / dt : Math.hypot(this.sim.vel[0], this.sim.vel[2]);
    this.locoU = (this.locoU ?? uNow) + (uNow - (this.locoU ?? uNow)) * (1 - Math.exp(-dt / 0.12));
    this.frame++; this.t += dt;
    this.lastPlayed[this.i] = this.t;
    const st = A.state[i], b = 1 - Math.exp(-dt * LN2 / 0.3);
    const ast = this.action ? ACT_STATE[this.action] : -1, aw = this.stateActW();
    for (let k = 0; k < 3; k++) {
      let tgt = st === k ? 1 : 0;
      if (ast >= 0) tgt = tgt * (1 - aw) + (ast === k ? 1 : 0) * aw;
      this.stateW[k] += (tgt - this.stateW[k]) * b;
    }
    this.updateAction(dt);
    return this.pose(dt);
  }

  // cmd: { held: bool, drop: bool (this frame), setDown: bool, squirm: bool, air: {height, vy} | null }
  interact(cmd, dt) {
    const prev = this.inter;
    if (this.jump) { /* jump in progress: ignore held/drop */ }
    else if (!cmd.held && this.inter === "held" && cmd.relocate) {
      // put down somewhere else (e.g. in front of the perch it was lifted from): glide x,z and support height
      const h0 = this.heldRoot ? this.heldDrop() : this.supportY, to = cmd.relocate;
      if (this.heldRoot) { this.charPos = [this.heldRoot[0], 0, this.heldRoot[2]]; this.heldRoot = null; }
      const T = cmd.drop ? Math.sqrt(2 * Math.max(h0 - to[1] + (cmd.air?.height ?? 0), 0.02) / 9.81) : 0.4;
      this.reloc = { from: [this.charPos[0], h0, this.charPos[2]], to, T, t: 0, drop: !!cmd.drop };
    }
    if (this.jump) { /* jump in progress */ }
    else if (cmd.held) {
      if (this.inter !== "held") { this.inter = "held"; this.interT = 0; }
    } else if (this.inter === "held" && this.heldRoot && !this.reloc) {
      // released from a hold_point: fall from where the hand left it and land there (the controller owns the height)
      const h0 = this.heldDrop(), x = this.heldRoot[0], z = this.heldRoot[2];
      this.charPos = [x, 0, z]; this.sim.pos = this.charPos.slice(); this.sim.vel = [0, 0, 0]; this.heldRoot = null;
      if (h0 > 0.03) {
        const T = Math.sqrt(2 * h0 / 9.81);
        this.reloc = { from: [x, this.supportY + h0, z], to: [x, this.supportY, z], T, t: 0, drop: true };
        this.inter = "air"; this.interT = 0; this.fallDur = T;
      } else { this.inter = "release"; this.interT = 0; }
    } else if (this.inter === "held") {
      if (cmd.drop) {
        this.inter = "air"; this.interT = 0;
        const h = cmd.air?.height ?? 0.6;
        this.fallDur = Math.sqrt(2 * Math.max(h, 0.05) / 9.81);
      } else if ((cmd.air?.height ?? 0) > 0.02) {           // set down but still off the ground: reach down, land
        this.inter = "air"; this.interT = 0; this.fallDur = Infinity;
      } else { this.inter = "release"; this.interT = 0; }    // set down at floor level: blend back
    }
    if (this.reloc) {                                      // gliding to the relocation target
      const R = this.reloc; R.t += dt; const f = clamp(R.t / R.T, 0, 1);
      this.charPos = [R.from[0] + (R.to[0] - R.from[0]) * f, 0, R.from[2] + (R.to[2] - R.from[2]) * f];
      this.supportY = R.drop ? Math.max(R.to[1], R.from[1] - 0.5 * 9.81 * R.t * R.t) : R.from[1] + (R.to[1] - R.from[1]) * smoothstep(f);
      this.sim.pos = this.charPos.slice(); this.sim.vel = [0, 0, 0];
      if (f >= 1) { this.supportY = R.to[1]; this.reloc = null; }
    }
    if (this.inter === "air") {
      const landed = (cmd.air ? cmd.air.height <= 0.005 && this.interT > 0.05 : this.interT >= Math.min(this.fallDur, 2)) && !this.reloc;
      if (landed) { this.inter = "land"; this.interT = 0; }
    }
    if (this.inter === "land" && this.interT > 0.25) { this.inter = "release"; this.interT = 0; }
    if (prev !== this.inter) this.interFrom = null;
    this.interT += dt;
    // weight toward the interaction pose
    const rate = { held: 1 / 0.35, air: 1 / 0.15, land: 1 / 0.06, release: -1 / 0.5,
      jprep: 1 / 0.25, jflight: 1 / 0.12, jland: 1 / 0.06 }[this.inter] ?? 0;
    this.interW = clamp(this.interW + rate * dt, 0, 1);
    if (this.inter === "release" && this.interW === 0) this.inter = null;
    this.jumpStep(dt);
    // dangle springs (only meaningful while held): pendulum ~1.2 Hz, light damping
    if (cmd.squirm && this.inter === "held") this.squirmT = 0;
    const om = 2 * Math.PI * 1.2, ze = 0.15;
    const vy = cmd.air?.vy ?? 0, ay = (vy - this.prevVy) / Math.max(dt, 1e-3); this.prevVy = vy;
    for (let i = 0; i < 8; i++) {
      let f = -om * om * this.dangle[i] - 2 * ze * om * this.dangleV[i];
      if (i % 2 === 0) f += -0.05 * ay;                                   // lift acceleration swings legs
      f += 0.6 * Math.sin(this.t * (1.3 + 0.37 * i) + i);                 // idle sway
      if (this.squirmT >= 0 && this.squirmT < 0.7 && i < 4) {             // squirm: alternating hind kicks
        const kick = Math.floor(this.squirmT / 0.18) % 2 === (i < 2 ? 0 : 1);
        if (kick) f += (i % 2 === 0 ? 90 : 25);
      }
      this.dangleV[i] += f * dt; this.dangle[i] += this.dangleV[i] * dt;
      this.dangle[i] = clamp(this.dangle[i], -0.9, 0.9);
    }
    if (this.squirmT >= 0) this.squirmT += dt;
  }

  heldDrop() {        // height of the held body above its support, in "air"-pose terms (where the fall starts)
    const air = this.actPoses.air;
    return Math.max(0, this.heldRoot[1] - this.supportY - (air ? air.root[1] : 0.27));
  }

  // Start a jump to `to` (canonical-space [x, y, z], y = target surface height).
  startJump(to, key, prep = null, low = false) {
    const from = [this.charPos[0], this.supportY, this.charPos[2]];
    const up = to[1] > from[1] + 0.05;
    const g = 9.81, apex = Math.max(from[1], to[1]) + (low ? 0.04 : 0.12);   // low (strike pounce): a flat arc
    const v0 = Math.sqrt(2 * g * Math.max(apex - from[1], 0.01));
    const T = v0 / g + Math.sqrt(2 * Math.max(apex - to[1], 0.01) / g);
    this.jump = { from, to, up, key, apex, v0, T, low, prep: prep ?? (up ? 1.1 : 0.45), yaw: Math.atan2(to[0] - from[0], to[2] - from[2]) };
    this.jumpDone = null;
    this.inter = "jprep"; this.interT = 0;
  }

  // ?legs=reachup (kim 2026-11-28, damian play_sequence.md "reachup"; jason): a rear-up hop at a raised toy. A vertical startJump (to = here): a 0.22 s
  // crouch-load, the hind feet off for 2 v0 / g (hop 8 cm -> ~0.25 s; 17 cm when the toy is >= 0.4 m up -> ~0.37 s), yaw toward the toy, the trunk pitched
  // up about the hips and the forepaws IK'd above the head in flight (interactionPose), then the usual land -> release
  startReach(toy, hop, high = false) {
    const from = [this.charPos[0], this.supportY, this.charPos[2]], g = 9.81, v0 = Math.sqrt(2 * g * hop);
    this.jump = { from, to: from.slice(), up: false, key: `reach${this.t.toFixed(3)}`, apex: from[1] + hop, v0, T: 2 * v0 / g, low: false, prep: 0.22,
      yaw: Math.atan2(toy[0] - from[0], toy[2] - from[2]), reach: { toy: toy.slice(), high } };
    this.jumpDone = null; this.inter = "jprep"; this.interT = 0; this.holdActForJump = !!this.action;
  }

  jumpStep(dt) {
    const J = this.jump; if (!J) return;
    if (this.inter === "jprep" && this.interT >= J.prep) { this.inter = "jflight"; this.interT = 0; }
    if (this.inter === "jflight") {
      const t = Math.min(this.interT, J.T), f = t / J.T;
      this.charPos = [J.from[0] + (J.to[0] - J.from[0]) * f, 0, J.from[2] + (J.to[2] - J.from[2]) * f];
      this.supportY = J.from[1] + J.v0 * t - 0.5 * 9.81 * t * t;                  // ballistic base height
      if (this.interT >= J.T) {
        this.inter = "jland"; this.interT = 0; this.supportY = J.to[1];
        this.charPos = [J.to[0], 0, J.to[2]];
        this.sim.pos = this.charPos.slice(); this.sim.vel = [0, 0, 0]; this.sim.acc = [0, 0, 0];
        this.locks = [null, null, null, null]; this.lockW = [0, 0, 0, 0];
      }
    }
    // (?legs=pounceland: a pounce holds its pin 0.7 s and releases from it)
    const PL = this.legOpt.has("pounceland") && J.pounce && this.actPoses.pounce_pin;
    if (this.inter === "jland" && this.interT > (PL ? 0.7 : 0.4)) { this.inter = "release"; this.interT = 0; this.lastInterPose = PL ? "pounce_pin" : "land"; }  // absorb + short pause
    if (this.inter === null && J) { this.jumpDone = J.key; this.jump = null; }
  }

  interactionPose(local, root) {
    if (!this.inter || this.interW <= 0) return root;
    let key = this.inter === "release" ? (this.lastInterPose ?? "land") : this.inter, key2 = null, mix = 0;
    const J = this.jump;
    if (this.inter === "jprep") key = "jump_crouch";
    else if (this.inter === "jflight") {
      const f = clamp(this.interT / J.T, 0, 1);
      if (J.up) { key = "jump_ext"; key2 = "air"; mix = smoothstep((f - 0.65) / 0.35); }
      else { key = "jump_crouch"; key2 = "jump_reach_down"; mix = smoothstep(f / 0.25) * (J.low ? 0.45 : 1); }   // down: straight into the reach (strike pounce: stays low)
      // ?legs=pounceland (kim 2026-11-27, damian / R8_02): a pounce leaps into the authored contact pose (forelegs out, chest low, rump high)
      if (this.legOpt.has("pounceland") && J.pounce && this.actPoses.pounce_contact) { key = "jump_crouch"; key2 = "pounce_contact"; mix = smoothstep(f / 0.6); }
    } else if (this.inter === "jland") {
      key = "land";
      // ?legs=pounceland: contact, then the pin (head down behind the paws) over 0.3 s
      if (this.legOpt.has("pounceland") && J?.pounce && this.actPoses.pounce_pin) { key = "pounce_contact"; key2 = "pounce_pin"; mix = smoothstep(this.interT / 0.3); }
    }
    if (J?.reach && this.inter === "jflight") { key = "jump_crouch"; key2 = null; mix = 0; }   // (?legs=reachup) the folded hind legs under the procedural rear below (jump_ext stacked on the rear put the head at 0.74 m)
    if (this.inter !== "release") this.lastInterPose = this.legOpt.has("pounceland") && J?.pounce && key2 && mix > 0.5 ? key2 : key;
    const P = this.actPoses[key]; if (!P) return root;
    const P2 = key2 ? this.actPoses[key2] : null;
    const w = smoothstep(this.interW);
    const aLocal = P.local.map((q, j) => (P2 ? qslerp(q, P2.local[j], mix) : q.slice()));
    const pRoot = P2 ? add(scl(P.root, 1 - mix), scl(P2.root, mix)) : P.root;
    if (this.inter === "jprep" && J) {
      // anticipation: stare at the landing edge, sink, treadle the hind paws + butt wiggle, weight back, launch
      const t = this.interT, P0 = this.lastPaws;
      const dist = Math.hypot(J.to[0] - J.from[0], J.to[2] - J.from[2]);
      const look = Math.atan2(J.to[1] - J.from[1] + 0.05, Math.max(dist, 0.1));           // gaze pitch to the edge
      aLocal[15] = qmul(qexp([-0.5 * look, 0, 0]), aLocal[15]);
      aLocal[16] = qmul(qexp([-0.5 * look, 0, 0]), aLocal[16]);
      // treadle + butt wiggle concentrated in the last ~0.6 s before lift-off, big enough to read from a metre away (tim /
      // damian r2 pass 8: the old 0.06 rad wiggle spread over the whole 1.1 s prep didn't read)
      const w0 = J.prep - 0.65, w1 = J.prep - 0.1;
      if (J.up && t > w0 && t < w1) {
        const ph = (t - w0) * 2 * Math.PI * 3.2, env = Math.sin(Math.PI * (t - w0) / (w1 - w0));
        aLocal[0] = qmul(qexp([0, 0.13 * env * Math.sin(ph * 1.5), 0]), aLocal[0]);
        aLocal[17] = qmul(qexp([0.16 * env * Math.max(0, Math.sin(ph)), 0, 0]), aLocal[17]);
        aLocal[21] = qmul(qexp([0.16 * env * Math.max(0, -Math.sin(ph)), 0, 0]), aLocal[21]);
      }
    }
    if (key === "held") {                       // dangling legs + squirm twist
      for (const [k, j] of [[0, 17], [1, 21], [2, 7], [3, 11]]) {
        const sc = k < 2 ? 1 : 0.35;
        aLocal[j] = qmul(qexp([this.dangle[k * 2] * sc, 0, this.dangle[k * 2 + 1] * sc * 0.5]), aLocal[j]);
      }
      if (this.squirmT >= 0 && this.squirmT < 0.9) {
        const tw = 0.25 * Math.sin(this.squirmT * 18) * (1 - this.squirmT / 0.9);
        aLocal[0] = qmul(qexp([0, tw, tw * 0.5]), aLocal[0]);
      }
    }
    const cy = qyaw(this.charYaw);
    aLocal[0] = qmul(cy, aLocal[0]);
    let aRoot = add(this.charPos, qrot(cy, pRoot));
    if (this.inter === "jprep" && J && J.up) {     // load: last 0.25 s before lift-off, sink 3 cm more with the weight back
      const ld = smoothstep(clamp((this.interT - (J.prep - 0.25)) / 0.2, 0, 1));
      aRoot = add(aRoot, add([0, -0.03 * ld, 0], qrot(cy, [0, 0, -0.025 * ld])));
    }
    if (key === "held" && this.holdPoint) {
      // hang from the hand (input.hold_point): the grip point (between the shoulders, just below) goes to the hand,
      // the rest hangs; never lower than the hind paws clearing the floor (else it would stand on them)
      const g = fk(aLocal, aRoot, this.off, this.parents).gp;
      const grip = add(scl(add(g[7], g[11]), 0.5), [0, -0.02, 0]);
      const hp = [this.holdPoint[0], this.holdPoint[1] - this.supportY, this.holdPoint[2]];
      let d = sub(hp, grip);
      const lowPaw = Math.min(g[20][1], g[24][1]) + d[1];
      if (lowPaw < 0.03) d = [d[0], d[1] + (0.03 - lowPaw), d[2]];
      aRoot = add(aRoot, d);
      this.heldRoot = aRoot;                                 // keep the body where the hand left it when released
    }
    if (this.inter === "release") {
      // blending back to the MM pose: paws step from where they landed to the MM pose's spots (lift, travel, set down)
      // instead of gliding with the blend (sadie: "floats across the floor in a crouch")
      if (!this.relFrom) this.relFrom = (this.lastPaws ?? []).map((p) => [p[0], Math.max(0, p[1] - this.supportY), p[2]]);
      const dgp = fk(local, root, this.off, this.parents).gp, prog = clamp(1 - this.interW, 0, 1);
      if (this.relFrom.length === 4) this.blendTargets = this.paws.map((paw, k) => {
        const st0 = [0, 0.15, 0.3, 0.45][k], pk = clamp((prog - st0) / 0.5, 0, 1), e = smoothstep(clamp((pk - 0.15) / 0.7, 0, 1));
        const dest = [dgp[paw][0], Math.min(dgp[paw][1], 0), dgp[paw][2]], t = add(scl(this.relFrom[k], 1 - e), scl(dest, e));
        const moving = Math.hypot(this.relFrom[k][0] - dest[0], this.relFrom[k][2] - dest[2]) > 0.01;
        t[1] = this.relFrom[k][1] * (1 - e) + dest[1] * e + (moving ? 0.03 * Math.sin(Math.PI * pk) ** 0.6 : 0);
        return t;
      });
    } else this.relFrom = null;
    if (this.inter === "jprep" && J) {
      // into the jump crouch: paws step from where they were to the crouch spots (0.3 s), then stay planted
      if (!this.jpFrom) this.jpFrom = (this.lastPaws ?? []).map((p) => [p[0], Math.max(0, p[1] - this.supportY), p[2]]);
      const dgp = fk(aLocal, aRoot, this.off, this.parents).gp, prog = clamp(this.interT / 0.3, 0, 1);
      if (this.jpFrom.length === 4) this.blendTargets = this.paws.map((paw, k) => {
        const st0 = [0, 0.15, 0.3, 0.45][k], pk = clamp((prog - st0) / 0.5, 0, 1), e = smoothstep(clamp((pk - 0.15) / 0.7, 0, 1));
        const dest = [dgp[paw][0], 0, dgp[paw][2]], t = add(scl(this.jpFrom[k], 1 - e), scl(dest, e));
        const moving = Math.hypot(this.jpFrom[k][0] - dest[0], this.jpFrom[k][2] - dest[2]) > 0.01;
        t[1] = this.jpFrom[k][1] * (1 - e) + (moving ? 0.03 * Math.sin(Math.PI * pk) ** 0.6 : 0);
        return t;
      });
    } else this.jpFrom = null;
    // (?legs=reachup) the rear: the trunk pitched up about the hips (the hind paws IK'd back under them), rising over the load's last 0.12 s (to 30 %), to full by
    // 40 % of the flight, held, level again by touch-down; in flight the forepaws reach up over the shoulders, at least 8 cm above the head top
    if (J?.reach && (this.inter === "jprep" || this.inter === "jflight" || this.inter === "jland")) {
      const T = J.T, tt = this.inter === "jprep" ? this.interT - J.prep : this.inter === "jflight" ? this.interT : T + this.interT;
      const pr = (x, a0, b0) => smoothstep(clamp((x - a0) / (b0 - a0), 0, 1));
      // (2026-12-17: still 40 % reared at touch-down, under the landing pose's folded forelegs the elbows rose into the face; peak contacts right after landing)
      // the trunk is level by touch-down
      const sR = tt < 0 ? 0.3 * pr(tt, -0.12, 0) : tt < T ? 0.3 + 0.7 * pr(tt, 0, 0.4 * T) - pr(tt, 0.65 * T, T) : 0;
      const rW = tt < 0 ? 0 : tt < T ? pr(tt, 0, 0.35 * T) : 1 - pr(tt, T, T + 0.15), phi = (J.reach.high ? 1.4 : 1.25) * sR;
      const fwd = qrot(qyaw(this.charYaw), [0, 0, 1]), lat = [fwd[2], 0, -fwd[0]];
      if (phi > 1e-3) {
        const g0 = fk(aLocal, aRoot, this.off, this.parents).gp, H = scl(add(g0[this.legs[this.paws[2]][0]], g0[this.legs[this.paws[3]][0]]), 0.5);   // pivot: the hips (about the paws the pelvis swung below the feet)
        const cand = [1, -1].map((sg) => { const Rq = qexp(scl(lat, sg * phi)), l = aLocal.slice(); l[0] = qmul(Rq, aLocal[0]); const r = add(H, qrot(Rq, sub(aRoot, H)));
          return { l0: l[0], r, hy: fk(l, r, this.off, this.parents).gp[16][1] }; });
        const up = cand[0].hy >= cand[1].hy ? cand[0] : cand[1]; aLocal[0] = up.l0; aRoot = up.r;
      }
      if (phi > 1e-3) {   // the hind paws back under the hips (the hop height is added with supportY): legs extended down from the pelvis
        let { gp, gr } = fk(aLocal, aRoot, this.off, this.parents);
        for (const k of [2, 3]) { const ch = this.legs[this.paws[k]], hp = gp[ch[0]]; legSolve(aLocal, gp, gr, this.off, this.parents, ch, [hp[0] - 0.02 * fwd[0], 0, hp[2] - 0.02 * fwd[2]], fwd, SIDE[k]); ({ gp, gr } = fk(aLocal, aRoot, this.off, this.parents)); }
      }
      if (rW > 1e-3) {
        let { gp, gr } = fk(aLocal, aRoot, this.off, this.parents);
        const toyL = [J.reach.toy[0], J.reach.toy[1] - this.supportY, J.reach.toy[2]], top = gp[16][1] + 0.03, sm = scl(add(gp[this.legs[this.paws[0]][0]], gp[this.legs[this.paws[1]][0]]), 0.5);
        for (const k of [0, 1]) {
          const ch = this.legs[this.paws[k]], sh = gp[ch[0]], Lf = 0.97 * (len(sub(gp[ch[1]], gp[ch[0]])) + len(sub(gp[ch[2]], gp[ch[1]])) + len(sub(gp[ch[3]], gp[ch[2]])));
          // up rather than out (at the toy's own xz the leg-length clamp left the paws at head height); either side of the head, 6 cm out from the midline
          // (at +-1.8 cm they converged over the face, elbows through the jaw / eyes in the cage solve)
          const lo = [sh[0] - sm[0], 0, sh[2] - sm[2]], ll = Math.hypot(lo[0], lo[2]) || 1;
          // (2026-12-17: 60 / 40 toward the toy put the forearms in front of the face, foreleg<->face contacts 46-69 pairs at the peak) mostly over the shoulders
          let tg = add(add(scl([sm[0], 0, sm[2]], 0.85), scl([toyL[0], 0, toyL[2]], 0.15)), scl(lo, 0.06 / ll)); tg[1] = Math.max(toyL[1], top + 0.08);
          const dv = sub(tg, sh), dl = len(dv); if (dl > Lf) tg = add(sh, scl(dv, Lf / dl));
          // (elbows out to the side, not along the facing: reared ~70 deg, the facing pole put the elbows level with the face, through the jaw / eyes)
          const lu = scl(lo, 1 / ll), pf = unit(add(scl(lu, SIDE[k]), scl(fwd, 0.3)));
          // (2026-12-17: the foreleg <-> face contacts peaked at touch-down, the straight blend from over the head to the landing pose swinging the forearms
          // down through the face) on the way down the path bulges forward, 10 cm ahead at mid-descent (0 at the top and at the bottom)
          let t2 = add(scl(gp[this.paws[k]], 1 - rW), scl(tg, rW)); if (tt > 0.5 * T) t2 = add(t2, scl(fwd, 0.4 * rW * (1 - rW)));
          legSolve(aLocal, gp, gr, this.off, this.parents, ch, t2, pf, SIDE[k]);
          ({ gp, gr } = fk(aLocal, aRoot, this.off, this.parents));
        }
      }
    }
    for (let j = 0; j < this.J; j++) if (!this.tail.includes(j)) local[j] = qslerp(local[j], aLocal[j], w);
    return add(scl(root, 1 - w), scl(aRoot, w));
  }

  setAction(name) { this.actReq = name && this.actions[name] ? name : null; }

  // Action phases: pre (blend MM -> first frame, stepping paws) -> enter (transition clip) -> hold ->
  // exit (transition clip) -> post (blend back to MM, stepping). Sit-based actions swap hold-to-hold.
  // Rolling entry (backlog walk -> sit): the action starts during the last slow strides. The body decelerates to `to`
  // (canonical) over T s (constant deceleration from the current speed), the paws step one at a time onto their
  // spots at the final position (hind first, forepaws planted last), and the enter clip (hind legs folding) starts
  // `overlap` s before the body comes to rest.
  // yaw1 (optional): the facing to end in, up to ~100 deg off the approach; the last strides curve round to it
  // (quadratic path whose first leg continues the current heading) while the body turns, done before the hind fold.
  startRoll(name, to, speed, yaw1 = null) {
    const d = Math.hypot(to[0] - this.charPos[0], to[2] - this.charPos[2]);
    const turn = yaw1 == null ? 0 : Math.abs(wrap(yaw1 - this.charYaw));
    const T = clamp(2 * d / Math.max(speed, 0.05), 0.45 + 0.5 * turn, 1.1 + 0.6 * turn);
    this.startAction(name);
    const h0 = [Math.sin(this.charYaw), 0, Math.cos(this.charYaw)];
    this.roll = { from: this.charPos.slice(), to: [to[0], 0, to[2]], ctrl: add(this.charPos, scl(h0, 0.6 * d)), T, t: 0,
                  overlap: Math.min(0.35, 0.45 * T), yaw0: this.charYaw, yaw1: yaw1 ?? this.charYaw };
    this.rollAct = name;
  }
  rollStep(dt) {                                           // advance the decelerating body (called while frozen)
    const R = this.roll; R.t += dt;
    const u = clamp(R.t / R.T, 0, 1), e = 1 - (1 - u) * (1 - u), a = 1 - e;
    this.charPos = [0, 1, 2].map((k) => (k === 1 ? 0 : a * a * R.from[k] + 2 * a * e * R.ctrl[k] + e * e * R.to[k]));
    const uy = clamp(R.t / Math.max(R.T - R.overlap - 0.1, 0.2), 0, 1);       // facing reached before the fold
    this.charYaw = wrap(R.yaw0 + wrap(R.yaw1 - R.yaw0) * smoothstep(uy));
    if (u >= 1) { this.roll = null; this.charYaw = R.yaw1; }
  }
  // the action's weight in the posture-state blend (tail carriage / wrap, breathing): for an action entered by a
  // transition clip it rises only as the haunches come down (from the clip's own pelvis drop), not during the strides
  stateActW() {
    if (!this.action) return 0;
    const sp = this.actions[this.action], c = sp.enter_clip ? this.transitions?.[sp.enter_clip] : null;
    if (!c || !["pre", "enter"].includes(this.actPhase)) return this.actW;
    if (this.actPhase === "pre") return 0;
    if (c.touch == null) {
      const y = c.root.map((r) => r[1]), y0 = y[0], y1 = y[y.length - 1];
      const f = Math.abs(y0 - y1) < 0.01 ? 0 : y.findIndex((v) => (y0 - v) / (y0 - y1) > 0.85);
      c.touch = Math.max(0, f) / Math.max(1, y.length - 1);
    }
    const u = this.actT / Math.max((c.local.length - 1) / c.fps, 1e-3);
    return smoothstep(clamp((u - (c.touch - 0.2)) / 0.2, 0, 1));
  }
  // the play package's pounce legs follow the wand (tim 2026-11-27, jason: QA #59 flip, wand-scoped; kim: never mid-action): ctl.setWandMode(on)
  // records the wish; it is applied when no action / jump / interaction runs, or as the next action starts. Explicit legs= / cat.json choices win
  applyWandLegs() { if (this.wandLegsWant == null || (this.action && this.actPhase !== "pre") || this.jump || this.inter) return;
    for (const x of WAND_LEGS) { if (this.legUser.has(x)) continue; if (this.wandLegsWant) this.legOpt.add(x); else this.legOpt.delete(x); } this.wandLegsApplied = this.wandLegsWant; this.wandLegsWant = null; }
  startAction(name) {
    this.roll = null;
    this.action = name; this.actPhase = "pre"; this.actT = 0; this.applyWandLegs();
    this.actFrom = this.lastPaws ? this.lastPaws.map((p) => p.slice()) : null;
  }
  // a hold whose pose differs from its clips' base (groom / bat: a paw raised off the sit) blends to and from the base
  // (0.4 s, as sit <-> groom swaps): the enter clip ends on the base and the exit clip starts on it, and switching in one
  // frame snapped the licking paw ~0.25 m at ~7.8 m/s at every groom entry / exit (jason 2026-11-19)
  offBase(sp) { return !!(sp.base && sp.pose !== sp.base && this.actPoses[sp.base]); }
  beginExit() {
    const sp = this.actions[this.action];
    if (sp.exit_clip && this.transitions?.[sp.exit_clip] && this.actPhase === "hold" && this.offBase(sp)) {
      this.swapFrom = this.layerPose(); this.actPhase = "unswap"; this.actT = 0;
    } else if (sp.exit_clip && this.transitions?.[sp.exit_clip]) { this.actPhase = "exit"; this.actT = 0; }
    else this.beginPost();
  }
  beginPost(dz = 0, stood = false) {
    // a live roll here is always a CANCEL (rollStep clears a finished one): keep the body where the roll curve has it.
    // Snapping charPos to roll.to jumped the root up to ~25 cm in one frame (~5 m/s) when the brain dropped then_action
    // mid-roll (kim 2026-11-19, brain_loop seed 13 wand 921 s); the MM sim is re-synced to the same spot
    if (this.roll) { this.roll = null; this.sim.pos = this.charPos.slice(); }
    // blend out from the weight the action actually had: cancelled in "pre" at w 0.13, post restarted at 1.0 (a pose pop)
    this.postW0 = this.actPhase === "pre" ? clamp(this.actW, 0, 1) : 1;
    this.postPose = this.layerPose();                       // last action-layer pose, blended out from
    this.postStood = stood;
    // the exit clip's last root already holds its travel (dz) that applyShift just moved charPos by: take it out, or the
    // body jumps forward by dz (~6 cm) in one frame at the end of every stand-up and slides back during post
    if (dz && this.postPose) this.postPose.root[2] -= dz;
    this.actPhase = "post"; this.actT = 0; this.postDest = null;
    this.actFrom = this.lastPaws ? this.lastPaws.map((p) => p.slice()) : null;
  }
  applyShift(dz) {                                          // a clip moved the pelvis along the body axis
    this.charPos = add(this.charPos, qrot(qyaw(this.charYaw), [0, 0, dz]));
    this.sim.pos = this.charPos.slice(); this.sim.vel = [0, 0, 0]; this.sim.acc = [0, 0, 0];
  }
  updateAction(dt) {
    const A = this.actions;
    // a pounce leaping straight out of a crouch action (kim 2026-11-19, tim's seed-13 46 s: wiggle -> 0.2 s stand blip -> leap
    // 1.2 s late): the crouch stays at full weight under the jump's wind-up and is dropped once the jump pose owns the body
    if (this.holdActForJump && this.action) {
      if (this.interW >= 1 || !this.inter) { this.action = null; this.actPhase = null; this.actW = 0; this.rollAct = null; this.holdActForJump = false; }
      else { this.actW = 1; return; }
    } else this.holdActForJump = false;
    if (!this.action) {
      if (this.actReq && len(this.sim.vel) < 0.05) {
        // turn in place to the requested facing first (e.g. toward the room after landing on a perch)
        const err = this.desiredYaw == null ? 0 : Math.abs(wrap(this.charYaw - this.desiredYaw));
        this.faceWait = (this.faceWait ?? 0) + dt;
        // (not the toy-play crouches: their hold pivots toward the toy itself, and with the toy under the chest the facing
        // never settles: tim's probe stood 1.3 s at full height waiting here before a crouch_watch)
        const pivotsInHold = !!this.toy && ["crouch_watch", "pounce_wiggle", "bat"].includes(this.actReq)
          && Math.hypot(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]) < 0.3;   // only where the facing can't settle
        if (pivotsInHold || err < 0.25 || this.faceWait > 2.5) { this.startAction(this.actReq); this.faceWait = 0; }
      } else this.faceWait = 0;
      this.actW = 0; return;
    }
    const sp = A[this.action], clip = (n) => (n ? this.transitions?.[n] : null);
    const dur = (c) => (c.local.length - 1) / c.fps;
    this.actT += dt; this.swClock = (this.swClock ?? 0) + dt;   // (swatslow: a clock no phase restart resets)
    if (this.actReq !== this.action && ["pre", "enter", "hold", "swap"].includes(this.actPhase)) {
      const nsp = this.actReq ? A[this.actReq] : null;
      // same pose, still blending in (the brain's strike gather: crouch_watch -> bat 0.35-0.5 s later, mid "pre"): hand the
      // action over in place. Cancelling pre went post -> pre again and spiked the root (gather-frame jerk p95 ~1000; kim)
      // (same BASE is enough, e.g. crouch_watch -> pounce_wiggle: the wiggle was cancelled through post + pre and only showed
      // for a fraction of the brain's wiggle; tim's strike kit)
      if (nsp && (this.actPhase === "pre" || this.actPhase === "enter") && !this.roll && nsp.base && nsp.base === sp.base && !sp.enter_clip && !nsp.enter_clip) {
        this.action = this.actReq;
      } else if (nsp && this.actPhase === "hold" && nsp.base && (nsp.base === sp.base || (this.strike && sp.base === "crouch" && nsp.base === "sit" && this.action !== "pin"))) {
        // (strike: crouch -> sit / bat_sit swaps in place too, the hips lowering into the sit; no crouch -> STAND -> sit-down)
        this.swapFrom = this.layerPose(); this.action = this.actReq; this.actPhase = "swap"; this.actT = 0;
      } else if (nsp && this.actPhase === "hold" && clip(`link_${this.action}_${this.actReq}`)) {
        // a direct link clip between the two holds (e.g. sit -> loaf: forepaws walk forward, no stand-up in between)
        this.linkTo = this.actReq; this.actPhase = "link"; this.actT = 0;
      // crouch -> creep (stalk tag, toy present, nothing else requested): a cat doesn't rise between the two. No exit
      // clip (it stood the body up to ~0.23 m); blend straight back to MM with the stalk lowering (~7.5 cm) already on
      } else if (this.actPhase === "hold" && !nsp && this.action === "crouch_watch" && this.stalk && this.toy) { this.beginPost(); this.creepLow = { t: 0, y: this.postPose?.root?.[1] ?? null }; }
      // (realsit: the real-sit crossfade goes back to the held pose before the exit clip starts from it)
      else if (this.actPhase === "hold") { if (!(this.rsW > 0)) this.beginExit(); }
      else if (this.actPhase === "pre") this.beginPost();
      // during "enter": finish the clip first, then exit from hold
    }
    // re-face during a hold: a new desired facing > 40 deg away for 0.3 s -> exit (stand), turn in place, re-enter
    // (actReq is unchanged, so the !action branch above turns first and then restarts the same action)
    const pivots = this.toy && ["crouch_watch", "pounce_wiggle", "bat"].includes(this.action);   // play pivots in place instead
    if (!pivots && this.actPhase === "hold" && this.actReq === this.action && this.desiredYaw != null
        && Math.abs(wrap(this.charYaw - this.desiredYaw)) > 0.7) {
      this.refaceT = (this.refaceT ?? 0) + dt;
      if (this.refaceT > 0.3 && !(this.rsW > 0)) { this.refaceT = 0; this.beginExit(); }
    } else this.refaceT = 0;
    const ph = this.actPhase;
    const preDur = this.roll ? this.roll.T - this.roll.overlap : 0.3;
    if (ph === "pre" && this.actT >= preDur) {
      if (clip(sp.enter_clip)) { this.actPhase = "enter"; this.actT = 0; } else { this.actPhase = "hold"; this.actT = 0; }
    } else if (ph === "enter" && this.actT >= dur(clip(sp.enter_clip))) {
      const ec = clip(sp.enter_clip), from = this.offBase(sp) ? this.layerPose() : null;
      this.applyShift(ec.shift); this.actPhase = "hold"; this.actT = 0;
      // the clip's last root already holds the shift applyShift just moved charPos by (as in beginPost)
      if (from) { if (ec.shift) from.root[2] -= ec.shift; this.swapFrom = from; this.actPhase = "swap"; }
    } else if (ph === "swap" && this.actT >= 0.4) { this.actPhase = "hold"; this.actT = 0; }
    else if (ph === "unswap" && this.actT >= 0.4) { this.actPhase = "exit"; this.actT = 0; }
    else if (ph === "link" && this.actT >= dur(clip(`link_${this.action}_${this.linkTo}`))) {
      const lc = clip(`link_${this.action}_${this.linkTo}`); this.applyShift(lc.shift ?? 0);
      this.action = this.linkTo; this.linkTo = null; this.actPhase = "hold"; this.actT = 0;
    }
    else if (ph === "hold" && sp.hold != null && this.actT >= sp.hold) { this.oneShot = true; this.beginExit(); }
    else if (ph === "exit" && this.actT >= dur(clip(sp.exit_clip))) {
      const sh = clip(sp.exit_clip).shift; this.applyShift(sh); this.beginPost(sh, true);
    } else if (ph === "post" && this.actT >= 0.35) {
      const ended = this.action; this.action = null; this.actPhase = null;
      // hand-off to MM: the paws stay where the action left them (MM may have switched clips during post, moving the DB
      // paw spots up to ~30 cm); footIk keeps them locked there, re-steps far ones (0.15 s) and releases the rest slowly
      if (this.lastPaws) { this.locks = this.lastPaws.map((p) => [p[0], 0, p[2]]); this.lockW = [1, 1, 1, 1]; this.lockRel = [0.25, 0.25, 0.25, 0.25]; this.relock = [null, null, null, null]; }
      // a one-shot (stretch) is marked done only if it is still what is requested: a NEW request that arrived during its post (the
      // brain's sit right after a stretch) was wiped here, oneShotDone then blocked it for the whole bout, and the MANN raw sit
      // played instead (pelvis 2.4 cm vs the authored 7.0; brain_loop seed 13, 78 s; kim 2026-11-21)
      if (this.oneShot) { if (this.actReq === ended) { this.oneShotDone = true; this.actReq = null; } this.oneShot = false; }
    }
    if (this.action !== this.rollAct) this.rollAct = null;
    // ?legs=realsit (kim 2026-11-23, jason: the cat's own lifted sit clips never played; every "sit" is the authored MANN sit_down +
    // a held pose): in the sit's hold, after RS_DELAY s, the held pose fades out over RS_FADE s and MM plays the sit frames with
    // the DB's real (non-MANN) clips strongly preferred (search: RS_PEN on the others); the fade reverses before the exit clip
    const rsWant = this.legOpt.has("realsit") && this.action === "sit" && this.actPhase === "hold" && this.actReq === this.action
      && this.actT > RS_DELAY && this.hasRealSit();
    this.rsW = this.action === "sit" && this.actPhase === "hold" ? clamp((this.rsW ?? 0) + (rsWant ? 1 : -1) * dt / RS_FADE, 0, 1) : 0;
    this.rsPref = this.rsW > 0 || rsWant;
    this.actW = this.roll ? clamp(this.roll.t / (this.roll.T - this.roll.overlap), 0, 1)
      : this.actPhase === "pre" ? clamp(this.actT / 0.3, 0, 1)
      : this.actPhase === "post" ? (this.postW0 ?? 1) * (1 - clamp(this.actT / 0.35, 0, 1)) : this.action ? 1 - smoothstep(this.rsW) : 0;
  }
  // (realsit) the DB has sit-state frames from real (non-MANN) clips; realMask: per clip, not a MANN clip
  hasRealSit() {
    if (this.realSitOk == null) { const A = this.db.A; this.realMask ??= (this.clipNames ?? []).map((n) => !/^mann\//.test(n)); this.realSitOk = false;
      for (let i = 0; i < this.db.M; i++) if (A.state[i] === 1 && A.valid[i] && this.realMask[A.clip[i]]) { this.realSitOk = true; break; } }
    return this.realSitOk;
  }

  clipFrame(c, t) {                       // {local, root} at time t (body frame, world-fixed for the clip)
    const x = clamp(t * c.fps, 0, c.local.length - 1), f0 = Math.floor(x), f1 = Math.min(f0 + 1, c.local.length - 1), u = x - f0;
    return { local: c.local[f0].map((q, j) => qslerp(q, c.local[f1][j], u)),
             root: [0, 1, 2].map((d) => c.root[f0][d] * (1 - u) + c.root[f1][d] * u) };
  }

  // the action layer's current pose in the body frame: {local, root}
  layerPose() {
    if (!this.action) return null;
    const sp = this.actions[this.action], tr = this.transitions ?? {};
    const hold = () => {
      const P = this.actPoses[sp.pose], loc = P.local.map((q) => q.slice());
      const D2R_ = Math.PI / 180;
      if (this.action === "sniff") {          // bursts of rapid small nose twitches + a slow forward reach of the neck
        const burst = smoothstep(clamp(Math.sin(2 * Math.PI * this.t / sp.burst_period) * 2 + 0.3, 0, 1));
        const tw = Math.sin(2 * Math.PI * sp.sniff_hz * this.t) * burst;
        const reach = 0.5 - 0.5 * Math.cos(2 * Math.PI * this.t / sp.reach_period);
        loc[15] = qmul(qexp([sp.reach_deg * D2R_ * reach, 0, 0]), loc[15]);
        loc[16] = qmul(qexp([sp.sniff_deg * D2R_ * tw, 0, 0]), loc[16]);
        // ?legs=nosedown (kim 2026-11-23, sadie #22: "the nose never goes down to the rug"; the sniff pose is the stand with a 6 deg
        // neck reach, head 0.21 m up, above the chest)
        if (this.legOpt.has("nosedown")) {
          // aim the head: rotate the chest (world shortest arc) so chest -> head points at a spot NOSE_Y (canonical m) above the floor,
          // NOSE_FWD ahead of the chest, then pitch the head NOSE_HEAD deg further nose-down; in slow dips (a partial lift every ~3 s).
          // Headless: head joint 0.21 -> 0.09-0.11 m (both cats), coco's jaw 0.18 -> 0.04-0.05 m
          const dip = 0.8 + 0.2 * Math.cos(2 * Math.PI * this.t / 3.1);
          // (pivot at the CHEST: neck -> head is only 3.5 cm canonical, chest -> neck 7 cm; the shoulders are counter-rotated so the
          // forelegs keep their carriage, and the leg IK re-plants the paws)
          const F0 = fk(loc, P.root, this.off, this.parents), N = F0.gp[6], H = F0.gp[16];
          const D = [H[0], NOSE_Y, N[2] + NOSE_FWD];
          const a = unit(sub(H, N)), b0 = unit(sub(D, N)), b = unit(add(scl(a, 1 - dip), scl(b0, dip)));
          const ax = cross(a, b), sn = len(ax), cs = dot(a, b);
          if (sn > 1e-6) { const ang = Math.atan2(sn, cs), u = scl(ax, 1 / sn), Rw = [u[0] * Math.sin(ang / 2), u[1] * Math.sin(ang / 2), u[2] * Math.sin(ang / 2), Math.cos(ang / 2)];
            const Gp = F0.gr[this.parents[6]], Gc = F0.gr[6], Gc2 = qmul(Rw, Gc); loc[6] = qmul(qinv(Gp), Gc2);
            for (const sj of [7, 11]) loc[sj] = qmul(qinv(Gc2), F0.gr[sj]); }
          loc[16] = qmul(qexp([NOSE_HEAD * D2R_ * dip, 0, 0]), loc[16]);
        }
      }
      if (["sit", "loaf", "sphinx", "sleep_curl", "sleep_side", "groom"].includes(this.action)) {
        // never frozen: slow weight shifts on two incommensurate periods (no visible loop); pelvis rolls/yaws a little,
        // spine1 and the hips counter-rotate so the front half and the paws stay put (breathing is the viewer's)
        const a1 = Math.sin(2 * Math.PI * this.t / 7.3), a2 = Math.sin(2 * Math.PI * this.t / 11.9 + 1.7);
        const sleepy = this.action.startsWith("sleep") ? 0.5 : 1;
        const R = qexp([0.012 * a2 * sleepy, 0.02 * a1 * sleepy, 0.025 * a2 * sleepy]), P0 = loc[0];
        const undo = qmul(qinv(P0), qmul(qinv(R), P0));
        loc[0] = qmul(R, P0); loc[1] = qmul(undo, loc[1]); loc[17] = qmul(undo, loc[17]); loc[21] = qmul(undo, loc[21]);
        loc[15] = qmul(qexp([0.03 * Math.sin(2 * Math.PI * this.t / 9.1 + 0.4) * sleepy, 0, 0]), loc[15]);   // head drift
      }
      if (this.action === "crouch_watch") {    // slow weight shifts while watching (rump + chest roll a little)
        const w1 = Math.sin(2 * Math.PI * 0.23 * this.t), w2 = Math.sin(2 * Math.PI * 0.37 * this.t + 1.1);
        loc[0] = qmul(qexp([0, 0.03 * w1, 0.04 * w2]), loc[0]);
        loc[1] = qmul(qinv(qexp([0, 0.03 * w1, 0.04 * w2])), loc[1]);
      }
      if (this.action === "pounce_wiggle") {   // butt wiggle: the rump sways, the front half and all paws stay put
        const ph = 2 * Math.PI * sp.wiggle_hz * this.t, P0 = loc[0];
        const Y = qexp([0, 0.09 * Math.sin(ph * 0.5), 0]);
        const undo = qmul(qinv(P0), qmul(qinv(Y), P0));       // counter-rotation in the pelvis frame
        loc[0] = qmul(Y, P0);
        loc[1] = qmul(undo, loc[1]); loc[17] = qmul(undo, loc[17]); loc[21] = qmul(undo, loc[21]);
      }   // (hind treadle + the bat swipes are paw IK targets in actionPose: planted paws must not slide)
      if (this.action === "head_bunt") {      // cheek rub: per stroke the head tips onto one cheek, sweeps sideways and
        const n = Math.floor(this.t / sp.rub_period), u = this.t / sp.rub_period - n;   // pushes forward; sides alternate
        const side = n % 2 ? -1 : 1, e = Math.sin(Math.PI * u) ** 2;
        loc[15] = qmul(qexp([-sp.rub_push * D2R_ * e, side * 0.9 * sp.rub_yaw * D2R_ * e, 0]), loc[15]);
        loc[16] = qmul(qexp([0, side * 0.6 * sp.rub_yaw * D2R_ * e, side * sp.rub_roll * D2R_ * e]), loc[16]);
      }
      if (this.action === "groom") {
        const ph = Math.sin(2 * Math.PI * sp.lick_hz * this.t);
        loc[16] = qmul(qexp([sp.lick_deg * Math.PI / 180 * ph, 0, 0]), loc[16]);
      }
      return { local: loc, root: P.root.slice() };
    };
    switch (this.actPhase) {
      case "pre": return tr[sp.enter_clip] ? this.clipFrame(tr[sp.enter_clip], 0) : hold();
      case "enter": return this.clipFrame(tr[sp.enter_clip], this.actT);
      case "exit": return this.clipFrame(tr[sp.exit_clip], this.actT);
      case "link": return this.clipFrame(tr[`link_${this.action}_${this.linkTo}`], this.actT);
      case "swap": { const a = this.swapFrom, b = hold(), u = smoothstep(this.actT / 0.4);
        return { local: a.local.map((q, j) => qslerp(q, b.local[j], u)), root: [0, 1, 2].map((d) => a.root[d] * (1 - u) + b.root[d] * u) }; }
      case "unswap": { const a = this.swapFrom, B = this.actPoses[sp.base], u = smoothstep(this.actT / 0.4);   // hold -> base (exit clip start)
        return { local: a.local.map((q, j) => qslerp(q, B.local[j], u)), root: [0, 1, 2].map((d) => a.root[d] * (1 - u) + B.root[d] * u) }; }
      case "post": return this.postPose;
      default: return hold();
    }
  }

  actionPose(local, root) {
    this.blendTargets = null;
    if (!this.action || this.actW <= 0) return root;
    const L = this.layerPose(); if (!L) return root;
    const w = smoothstep(this.actW), cy = qyaw(this.charYaw);
    const aLocal = L.local.map((q) => q.slice());
    aLocal[0] = qmul(cy, aLocal[0]);
    let aRoot = add(this.charPos, qrot(cy, L.root));
    if ((this.actPhase === "pre" || this.actPhase === "post" || this.roll) && this.actFrom) {   // stepping paws while blending
      let fl = aLocal;
      if (this.roll) { fl = L.local.map((q) => q.slice()); fl[0] = qmul(qyaw(this.roll.yaw1), fl[0]); }
      const [dl, dr] = this.roll ? [fl, add(this.roll.to, qrot(qyaw(this.roll.yaw1), L.root))] : this.actPhase === "pre" ? [aLocal, aRoot] : [local, root];
      let dgp = fk(dl, dr, this.off, this.parents).gp;
      if (this.actPhase === "post") {                 // freeze where the paws go (on the floor) at the start of post
        // after a stand-up clip the paws stay where it stood the cat up (a proper stance); stepping them to the MM pose's
        // spots pulled them to whatever stance MM was in (dog getting-up frames: fore-hind 0.19 vs 0.28 m) and the locks
        // held it: a hunched, arched stand for ~1.5 s after every loaf/sit (damian #5)
        if (!this.postDest) this.postDest = this.postStood && this.actFrom ? this.actFrom.map((q) => [q[0], 0, q[2]])
          : this.paws.map((p) => [dgp[p][0], 0, dgp[p][2]]);   // ON the floor (y 0, as footIk's locks): min(y, 0) took the MM
          // pose's paw height when it was below the floor, e.g. MM lowered by the held stalk drop with straight legs (-6 cm; jack)
        dgp = dgp.slice(); this.paws.forEach((p, k) => { dgp[p] = this.postDest[k]; });
      }
      const prog = this.roll ? clamp(this.roll.t / this.roll.T, 0, 1) : clamp(this.actT / (this.actPhase === "pre" ? 0.3 : 0.35), 0, 1);
      this.blendTargets = this.paws.map((paw, k) => {
        // rolling entry: walk-order footfalls LH, LF, RH, RF, each a 0.4 window, forepaws planted last (by 0.95)
        // ?legs=sitstep (kim 2026-11-23, tim's woturn kit / sadie #18 coco "frog-splay on the first spring": at every walk -> sit the
        // two hind steps overlapped (windows 0.3-0.8 / 0.45-0.95) with a fixed 3 cm lift, so both hind paws were 3-4 cm up together
        // for several ticks, 4-8 cm on the rendered cage): in a pre / post blend the hind steps are strictly one after the other
        // (0-0.45, 0.5-0.95; forepaws 0.15 / 0.3) and the lift follows the step length (0.4 x distance, <= 3 cm; none under 2 cm)
        // (sitstep v2: the browser's walk -> sit is the ROLLING entry (then_action while walking, gait still at full weight), which
        // v1 skipped: it gets the same rules, with roll windows hind 0-0.35 / 0.45-0.8, fore 0.25 / 0.6)
        const SS = this.legOpt.has("sitstep"), dist = Math.hypot(this.actFrom[k][0] - dgp[paw][0], this.actFrom[k][2] - dgp[paw][2]);
        // (sitstep: a hind paw caught mid-swing when the blend starts goes first, so it lands before the other hind lifts)
        // (v2: the hind farther from its destination steps first: in the roll the planted trailing hind's spot falls behind as the
        // body rolls forward, the straightened leg can't reach it and the paw hangs 3-5 cm up; an airborne hind lands via fromY)
        const dH = (j) => Math.hypot(this.actFrom[j][0] - dgp[this.paws[j]][0], this.actFrom[j][2] - dgp[this.paws[j]][2]);
        const hindFirst = SS && dH(3) > dH(2) ? 3 : 2;
        const st = SS ? (k >= 2 ? (k === hindFirst ? 0 : (this.roll ? 0.45 : 0.5)) : (this.roll ? [0.25, 0.6] : [0.15, 0.3])[k]) : this.roll ? [0.2, 0.55, 0, 0.35][k] : [0, 0.15, 0.3, 0.45][(k + (this.actPhase === "post" ? 2 : 0)) % 4];
        const win = SS ? (this.roll ? 0.35 : 0.45) : this.roll ? 0.4 : 0.5;
        const pk = clamp((prog - st) / win, 0, 1), e = smoothstep(clamp((pk - 0.15) / 0.7, 0, 1));
        const t = add(scl(this.actFrom[k], 1 - e), scl(dgp[paw], e));
        const moving = dist > (SS ? 0.02 : 0.01), liftH = SS ? Math.min(0.03, 0.4 * dist) : 0.03;
        // (sitstep v2, tim's browser dump: the sit's pre often starts mid-stride with the gait at full weight, so actFrom holds the
        // hind paws' mid-swing heights, 3-5 cm, and the base term kept them there until each paw's own window: both hinds flat at
        // 4-5 cm for 0.3-0.4 s. An airborne start height now lands over the first 20 % of the blend; the own step lift still adds)
        const fromY = SS ? this.actFrom[k][1] * (1 - smoothstep(clamp(prog / 0.2, 0, 1))) : this.actFrom[k][1];
        // (and the destination is the floor, as postDest: in the roll the rolled pose's paw spots sat several cm up, so the blend
        // carried the hind paws up to 7 cm)
        const toY = SS ? Math.min(dgp[paw][1], 0) : dgp[paw][1];
        t[1] = fromY * (1 - e) + toY * e + (moving ? liftH * Math.sin(Math.PI * pk) ** 0.6 : 0);
        t[1] = Math.max(t[1], 0);   // never through the floor (jason: a bat blend-out started with a fore paw at -5.5 cm)
        return t;
      });
    }
    if (["pounce_wiggle", "bat", "crouch_watch", "bat_sit", "pin"].includes(this.action) && (this.actPhase === "hold" || this.actPhase === "swap")) {
      // paws by IK from the plain hold pose: planted ones stay exactly put; wiggle = alternating small hind lifts
      // (treadle); bat = one forepaw at a time lifts first, then reaches forward at the toy, and comes back down
      const sp = this.actions[this.action], Pp = this.actPoses[sp.pose];
      const pl = Pp.local.map((q) => q.slice()); pl[0] = qmul(cy, pl[0]);
      const g0 = fk(pl, add(this.charPos, qrot(cy, Pp.root)), this.off, this.parents).gp, fwd = qrot(cy, [0, 0, 1]);
      // planted paws stay where they are; when the body pivots, a paw that lags > 3.5 cm from its pose spot re-steps
      // (0.18 s, 2.5 cm lift; one at a time, or while pivoting a diagonal pair together at 0.15 s so the paws keep up with
      // the faster 110 deg/s pivot: one-at-a-time cycles 4 paws in ~0.75 s and a forepaw would lag ~20 cm)
      // (a swap to another hold, e.g. crouch -> sit in strike, keeps the planted spots; the lag re-step below walks them over)
      if (!this.hp) { this.hp = this.paws.map((paw) => g0[paw].slice()); this.hpStep = []; this.hpAction = this.action; }
      else if (this.hpAction !== this.action) { this.hpAction = this.action; this.tapK = null; this.pinS = null; this.tapT0 = this.actT; }
      if (!Array.isArray(this.hpStep)) this.hpStep = this.hpStep ? [this.hpStep] : [];
      // ?legs=pivstep (tim 2026-11-23, jason / kim: crouch_watch pivot skating = "IK ok, paw target moving"): the plain smoothstep
      // moved the paw sideways from t = 0 while the lift was still < 1 cm, so every re-step dragged at contact height. Now shaped like
      // the pre/post steps: lift first (3 cm, sin^0.6), horizontal only over tau 0.15-0.85, the landing spot frozen from tau 0.85
      // (the pose spot keeps turning with the body); while pivoting the spot is led by the turn rate, so the paw lands where its
      // pose spot will be. Planning: re-step at 2.5 cm lag while pivoting, and the other diagonal pair may start once the current
      // one is past mid-step (the paws keep up with the 110 deg/s pivot instead of trailing ~20 cm)
      const PS = this.legOpt?.has("pivstep"), pv = PS && this.pivoting ? (this.pivV ?? 0) : 0;
      const lead = (q, dl) => { if (!dl) return q.slice(); const c = Math.cos(dl), s_ = Math.sin(dl), x = q[0] - this.charPos[0], z = q[2] - this.charPos[2];
        return [this.charPos[0] + x * c + z * s_, q[1], this.charPos[2] - x * s_ + z * c]; };
      for (const S_ of this.hpStep) {
        S_.t += DT; const to0 = g0[this.paws[S_.k]];
        if (PS) {
          const tau = clamp(S_.t / S_.T, 0, 1), e = smoothstep(clamp((tau - 0.15) / 0.7, 0, 1));
          const to = S_.land ?? lead(to0, pv * Math.max(0, 0.85 * S_.T - S_.t + 0.12));
          if (tau >= 0.85 && !S_.land) S_.land = to.slice();
          this.hp[S_.k] = add(scl(S_.from, 1 - e), scl(to, e)); this.hp[S_.k][1] = to[1] + 0.03 * Math.sin(Math.PI * tau) ** 0.6;
          if (S_.t >= S_.T) this.hp[S_.k] = to.slice();
          continue;
        }
        const u = smoothstep(clamp(S_.t / S_.T, 0, 1)), to = to0;
        this.hp[S_.k] = add(scl(S_.from, 1 - u), scl(to, u)); this.hp[S_.k][1] = to[1] + 0.025 * Math.sin(Math.PI * clamp(S_.t / S_.T, 0, 1));
        if (S_.t >= S_.T) this.hp[S_.k] = to.slice();
      }
      this.hpStep = this.hpStep.filter((S_) => S_.t < S_.T);
      // (kim review: at most 2 paws in the air: a paw counts as airborne until tau 0.92 (lift < 1.5 cm), so the next pair starts as the
      // current one touches down, never while it is still up: 4 paws up read as a hop)
      const air = this.hpStep.filter((S_) => S_.t < 0.92 * S_.T).length;
      if (PS && this.pivoting && this.hpStep.length && air < 2) {
        const busy = new Set(this.hpStep.map((S_) => S_.k)), lagP = this.paws.map((paw, k) => Math.hypot(this.hp[k][0] - g0[paw][0], this.hp[k][2] - g0[paw][2]));
        const free = [0, 1, 2, 3].filter((k) => !busy.has(k) && lagP[k] > 0.025).sort((a, b) => lagP[b] - lagP[a]);
        if (free.length) { const k = free[0], dg = [3, 2, 1, 0][k];
          this.hpStep.push({ k, from: this.hp[k].slice(), t: 0, T: 0.2 });
          if (air === 0 && !busy.has(dg) && lagP[dg] > 0.025) this.hpStep.push({ k: dg, from: this.hp[dg].slice(), t: 0, T: 0.2 }); }
      }
      if (!this.hpStep.length) {
        const lag = this.paws.map((paw, k) => Math.hypot(this.hp[k][0] - g0[paw][0], this.hp[k][2] - g0[paw][2]));
        let worst = -1, wd = PS && this.pivoting ? 0.025 : 0.035; lag.forEach((dd, k) => { if (dd > wd) { wd = dd; worst = k; } });
        if (worst >= 0) {
          const T = PS ? (this.pivoting ? 0.2 : 0.22) : this.pivoting ? 0.15 : 0.18, dg = [3, 2, 1, 0][worst];
          this.hpStep.push({ k: worst, from: this.hp[worst].slice(), t: 0, T });
          if (this.pivoting && lag[dg] > 0.02) this.hpStep.push({ k: dg, from: this.hp[dg].slice(), t: 0, T });
        }
      }
      this.blendTargets = this.hp.map((p) => p.slice());
      if (this.action === "crouch_watch") {
        // watching is not frozen: every ~3.7 s one forepaw taps (lift 3 cm, reach 5 cm, set back), alternating sides
        const per = 3.7, n = Math.floor(this.actT / per), f = (this.actT - n * per) / 0.55;
        if (n >= 1 && f < 1) {
          const k = n % 2, lift = 0.03 * Math.sin(Math.PI * f) ** 0.7, reach = 0.05 * Math.sin(Math.PI * clamp((f - 0.1) / 0.8, 0, 1)) ** 2;
          this.blendTargets[k] = add(this.blendTargets[k], add(scl(fwd, reach), [0, lift, 0]));
        }
      } else if (this.action === "bat_sit" || (this.strike && this.action === "bat")) { if (this.toy) {
        // R8_01: one fore paw: lift 0.1 s to ~25% of the leg (a little back) -> 0.15 s forward-DOWN onto the toy -> press 0.1 s ->
        // drag back along the floor 0.15 s; repeats every 0.5 s with the same paw (camera side when known). From the sit
        // (bat_sit), or from the crouch when the cat is already crouched (strike bat: no stand-up crouch -> sit)
        if (this.tapK == null) { const d0 = Math.hypot(this.hp[0][0] - this.toy[0], this.hp[0][2] - this.toy[2]), d1 = Math.hypot(this.hp[1][0] - this.toy[0], this.hp[1][2] - this.toy[2]);
          this.tapK = this.tailSide ? (this.tailSide > 0 ? 0 : 1) : d0 <= d1 ? 0 : 1; }
        // (full leg: tim v6, the seated paw stopped 7-13 cm short of the toy at 97%)
        // strike_wait (brain: the toy is moving): paw at home, and the tap cycle restarts so the next tap begins at the pause
        // squared up (jason: a cat squares up, then swats, never mid-pivot): chest within 20 deg of the toy, not turning
        { const e_ = wrap(Math.atan2(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]) - this.charYaw);
          // (close in, < 0.18 m from the root, where the pivot never turns onto it: squared = the toy within 8 cm of the body axis)
          const td_ = Math.hypot(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]), onAxis = td_ <= 0.18 ? Math.abs(td_ * Math.sin(e_)) < 0.08 : Math.abs(e_) < 0.35;
          this.squared = !this.strike || (onAxis && !this.pivoting && Math.abs(this.pivV ?? 0) < 0.5); }
        const hold = this.strikeWait || !this.squared;
        if (hold || (this.tapT0 ?? 0) > this.actT) this.tapT0 = this.actT;   // (also: actT restarts at swap -> hold)
        const k = this.tapK, home = this.hp[k], Lf = Math.min((this.action === "bat_sit" ? 1.0 : 0.97) * this.legLen[k], this.legReachC?.[k] ?? Infinity), T_ = sp.tap_s ?? 0.5,
          tt = hold ? 0 : Math.max(0, this.actT - (this.tapT0 ?? 0)) % T_;
        // seated: the forequarters pitch down ~26 deg about the hips (shoulder 0.247 high vs a 0.228 leg, canonical: it can only reach the floor ahead once the shoulder drops) (R8_01: "forequarters lowered"); a sitting shoulder is about
        // a leg-length high, so even a straight leg reached only a few cm along the floor (hits stopped 6-8 cm short: tim s9)
        const sitP = this.action === "bat_sit" ? 0.45 * smoothstep(clamp(this.actT / 0.3, 0, 1)) : 0, pAx = unit(cross([0, 1, 0], fwd));
        this.sitPitch = sitP ? { a: sitP, axis: pAx, pivot: g0[0].slice() } : null;
        const shR = g0[this.legs[this.paws[k]][0]];
        const sh0 = sitP ? add(g0[0], qrot(qexp(scl(pAx, sitP)), sub(shR, g0[0]))) : shR, toH = sub([this.toy[0], 0, this.toy[2]], [sh0[0], 0, sh0[2]]);
        // the seated cat leans its forequarters toward the toy by the reach deficit (<= 8 cm): seated taps landed 9-10 cm short
        // (tim's v5); the crouch tap needs none
        const need = this.action === "bat_sit" ? Math.max(0, len(sub([this.toy[0], 0.015, this.toy[2]], sh0)) - Lf) : 0;
        this.batLeanT = len(toH) > 1e-6 ? scl(unit(toH), Math.min(0.08, need)) : [0, 0, 0];
        const sh = add(sh0, this.batLeanT);
        let hit = [this.toy[0], 0.015, this.toy[2]]; { const dv = sub(hit, sh), dl = len(dv); this.tapDbg = { deficit: dl - Lf, Lf, shH: sh[1], hor: Math.hypot(dv[0], dv[2]) }; if (dl > Lf) hit = add(sh, scl(dv, Lf / dl)); }
        // apex: R8_01 lifts the paw to 25-45% of shoulder height; 1/3 of the (pitched) shoulder height, at least 25% of the leg
        // (tim s14: 0.25 Lf lifted 3.2-4.8 cm, ~20% of the sitting shoulder)
        const lift = this.strike ? Math.max(0.25 * Lf, sh[1] / 3) : 0.25 * Lf;
        const apex = add(home, add(scl(fwd, -0.015), [0, lift, 0])), over = add(hit, [0, 0.15 * Lf, 0]);
        let p;
        if (tt < 0.1) { const e = smoothstep(tt / 0.1); p = add(scl(home, 1 - e), scl(apex, e)); }
        else if (tt < 0.25) { const u = smoothstep((tt - 0.1) / 0.15), a_ = 1 - u; p = add(add(scl(apex, a_ * a_), scl(over, 2 * a_ * u)), scl(hit, u * u)); }
        else if (tt < 0.35) p = [hit[0], 0.012, hit[2]];
        else { const e = smoothstep((tt - 0.35) / 0.15); p = add(scl([hit[0], 0.012, hit[2]], 1 - e), scl(home, e)); p[1] = Math.max(p[1], 0.008); }   // dragged along the floor
        this.blendTargets[k] = p; this.batStrike = tt >= 0.25 && tt < 0.35 ? { k, hit, miss: false } : null;
        // (tim s19: hits still 6-12 cm short with the toy held in reach) the seated tap never set batAim, so on the target
        // skeleton (r2) the tapping paw followed the canonical paw through copied rotations + the girdle offset and stopped
        // short; the retarget paw IK now follows this trajectory itself (world = canonical x s + origin), plus its reach lean
        this.strikeDbg = { tt: +tt.toFixed(3), hold, wait: !!this.strikeWait, sq: !!this.squared, k, Lf: +Lf.toFixed(3), def: +this.tapDbg.deficit.toFixed(3), ph: this.actPhase, actT: +this.actT.toFixed(2), hit, p: p.slice(), toy: this.toy.slice() };
        this.batAim = hold ? null : { k, w: tt < 0.1 ? smoothstep(tt / 0.1) : tt < 0.35 ? 1 : 1 - smoothstep((tt - 0.35) / 0.15), pt: p.slice() };
        // contacts: the tapping paw is off the floor except while it presses / drags (the stale hold contacts counted every
        // tap as a planted paw skidding: brain_loop skating 15.9 -> 18.0% when the taps got longer; viewer paw shadows too)
        this.stance = [true, true, true, true]; this.stance[k] = tt >= 0.25;
      } } else if (this.action === "pin") { if (this.toy) {
        // R8_02: the "pounce" is a lunge-pin: the body slides forward (0.2 s) so both fore paws land ON the toy, chest down,
        // rump up, no flight; held until the brain moves on (head down: lookAtToy)
        if (!this.pinS) {
          const dir = unit([this.toy[0] - this.charPos[0], 0, this.toy[2] - this.charPos[2]]), fm = scl(add(this.hp[0], this.hp[1]), 0.5);
          const reach = Math.hypot(fm[0] - this.charPos[0], fm[2] - this.charPos[2]) + 0.45 * this.legLen[0];
          const Lp = clamp(Math.hypot(this.toy[0] - this.charPos[0], this.toy[2] - this.charPos[2]) - reach, 0, 0.4);
          this.pinS = { from: this.charPos.slice(), dir, L: Lp, f0: [this.hp[0].slice(), this.hp[1].slice()], t: 0 };
        }
        // own clock: actT restarts at swap -> hold, which snapped the body back to the start and lunged again (4-11 m/s spikes)
        const P_ = this.pinS; P_.t += DT; const e = smoothstep(clamp(P_.t / 0.2, 0, 1));
        this.charPos = add(P_.from, scl(P_.dir, P_.L * e)); this.sim.pos = this.charPos.slice();
        const lat = [P_.dir[2], 0, -P_.dir[0]];
        for (const k of [0, 1]) { const tgt = add([this.toy[0], 0.012, this.toy[2]], scl(lat, (k === 0 ? 1 : -1) * 0.035));
          this.blendTargets[k] = add(scl(P_.f0[k], 1 - e), scl(tgt, e)); this.blendTargets[k][1] += 0.05 * Math.sin(Math.PI * e); }
        this.pinPose = { e, axis: unit(cross([0, 1, 0], fwd)) };
      } } else if (this.action === "pounce_wiggle") {
        const ph = 2 * Math.PI * sp.wiggle_hz * this.t;
        if (this.legOpt.has("wiggle")) {
          // ?legs=wiggle (kim 2026-11-20, jason after kit6: the +-3.5 cm sway read 2/11, the end-of-wiggle paw lift read): the hind paws
          // tread alternately (3.5 cm lifts, 2.5 Hz per pair), the rump shifts onto the planted side (+-5.5 cm about the shoulders,
          // locked to the tread), ramped in over 0.3 s; tail-tip twitch at the strike amplitude (pose layer); head stays on the toy (look-at)
          const u = 2 * Math.PI * 2.5 * this.actT, ramp = smoothstep(clamp(this.actT / 0.3, 0, 1)), sn = Math.sin(u);
          this.blendTargets[2][1] += 0.035 * ramp * Math.max(0, sn) ** 0.7; this.blendTargets[3][1] += 0.035 * ramp * Math.max(0, -sn) ** 0.7;
          const shM = scl(add(g0[7], g0[11]), 0.5), hpM = scl(add(g0[17], g0[21]), 0.5), span = Math.max(Math.hypot(shM[0] - hpM[0], shM[2] - hpM[2]), 0.05);
          this.wigSway = { a: -(0.055 / span) * sn * ramp, pivot: shM };
        } else {
        this.blendTargets[2][1] += 0.015 * Math.max(0, Math.sin(ph)); this.blendTargets[3][1] += 0.015 * Math.max(0, -Math.sin(ph));
        }
        if (!this.legOpt.has("wiggle") && (this.strike || this.legOpt.has("sway"))) {   // the rump swings side to side (pelvis +-3.5 cm, 2 Hz) about the shoulders; all four paws stay planted (was strike-only at +-5.5;
          // the default 0.09 rad pelvis yaw alone read 0/5 as a wiggle on tim's proxy kit, jason 2026-11-20)
          const shM = scl(add(g0[7], g0[11]), 0.5), hpM = scl(add(g0[17], g0[21]), 0.5), span = Math.max(Math.hypot(shM[0] - hpM[0], shM[2] - hpM[2]), 0.05);
          this.wigSway = { a: (0.035 / span) * Math.sin(2 * Math.PI * 2 * this.actT) * smoothstep(clamp(this.actT / 0.2, 0, 1)), pivot: shM };
        }
      } else {
        // bat (tim / damian r2 pass 8: "the cat never swats"): each swipe AIMS at the toy. The forepaw nearer the toy
        // (alternating when it's centred) lifts, arcs onto the toy (clamped to 92% of the foreleg's reach from the
        // shoulder), touches it, and returns to its planted spot. Without a toy: the old fixed forward swipe.
        // ?legs=batpeak (kim 2026-11-20, jason: legs readable through pose / timing): the apex goes 4 cm OUTWARD (paw clear of the
        // chest silhouette) and 2 cm higher, and is HELD ~0.13 s before the strike; strike / contact / return keep their absolute
        // durations (cycle 0.45 -> ~0.58 s)
        const peak = !this.strike && this.legOpt.has("batpeak"), hz_ = peak ? sp.swipe_hz / 1.29 : sp.swipe_hz;
        const u = this.actT * hz_, n = Math.floor(u), f = u - n;   // (from the hold start: no half swipe first)
        if (this.toy) {
          if (this.batSwipe !== n) {        // choose the paw once per swipe
            const d0 = Math.hypot(this.hp[0][0] - this.toy[0], this.hp[0][2] - this.toy[2]), d1 = Math.hypot(this.hp[1][0] - this.toy[0], this.hp[1][2] - this.toy[2]);
            // camera-side paw when the viewer tells us which flank faces it (input.tail_side, +1 = left: damian pass 10, the
            // far paw was hidden by the chest); else the nearer paw, alternating when the toy is centred
            this.batSwipe = n; this.batK = this.tailSide ? (this.tailSide > 0 ? 0 : 1) : Math.abs(d0 - d1) < 0.02 ? n % 2 : d0 < d1 ? 0 : 1;
          }
          const k = this.batK, home = this.hp[k], Lf = 0.97 * this.legLen[k];
          // lean into the swat: during the reach the body shifts toward the toy by the reach deficit (<= 10 cm, the
          // planted paws stay put by IK); the shoulder is taken from the leaned pose
          const env = f < 0.3 ? 0 : f < 0.55 ? smoothstep((f - 0.3) / 0.25) : f < 0.65 ? 1 : 1 - smoothstep((f - 0.65) / 0.35);
          const sh0 = g0[this.legs[this.paws[k]][0]], toH = sub([this.toy[0], 0, this.toy[2]], [sh0[0], 0, sh0[2]]);
          const need = Math.max(0, len(sub([this.toy[0], Math.max(this.toy[1], 0.015), this.toy[2]], sh0)) - Lf);
          const leanV = len(toH) > 1e-6 ? scl(unit(toH), Math.min(0.14, need)) : [0, 0, 0];
          // (round 9 root lock) under swatknock the lean is frozen while a run is on (the root drifted 5 cm median per swat in round 8b)
          this.batLeanT = this.legOpt.has("swatknock") && this.swInRun ? (this.swLeanLock ??= leanV) : leanV;   // leans in and stays leaned while batting (low-passed below; per-swipe pumping jolted the root)
          const sh = add(sh0, leanV);
          let hit = [this.toy[0], Math.max(this.toy[1], 0.015), this.toy[2]];
          const dv = sub(hit, sh), dl = len(dv); if (dl > Lf) hit = add(sh, scl(dv, Lf / dl));
          const sideO = scl([fwd[2], 0, -fwd[0]], k === 0 ? 1 : -1);   // outward for this fore paw
          // ?legs=swatknock (tim 2026-11-28, damian play_sequence.md 58fde3e): the swatslow swat without press / drag: cock 0.17, hold 0.13, strike 0.10,
          // the paw planted where the toy was 0.10 s (a beat, not a twitch), set back 0.10 s: a ~0.6 s cycle; the toy is knocked by the wand's kick
          const KNOCK = this.legOpt.has("swatknock");
          if ((this.legOpt.has("swatslow") || KNOCK) && !this.strike) {
            // ?legs=swatslow (tim 2026-11-27, damian docs/play_sequence.md "A legible swat", kim's review notes): one swat ~0.95 s on its own
            // latched clock (actT restarts at swap / hold, which cut longer swings): cock 0.18 s out and up to the apex (0.42 x shoulder height,
            // 9 cm from the midline = chest half-width + 3 cm, 6 cm ahead of the shoulders, within reach), HOLD 0.12 s (2 mm tremble),
            // strike 0.10 s hooking down onto the toy (latched at the strike), press 0.10 s, drag back along the floor 0.35 s, set down 0.10 s
            // (swatknock, damian round 2: an AMBUSH hold) the cocked paw holds fully still >= 0.12 s, then strikes once the toy's predicted point (now +
            // velocity x 0.10 s, the strike time) is within the leg's reach, or at 0.30 s anyway (a miss); the strike aims at that predicted point. Phase
            // times are set per swat: cock 0.17, hold to the strike, strike 0.10, planted 0.10, set 0.10
            // (round 3, damian: airborne must stay 0.3-0.5 s: cock 0.15, hold 0.12-0.25, strike 0.10 -> 0.37-0.50)
            // (round 7, damian: an ABORT instead of a timeout strike) an aborted cock lowers from the apex to home over 0.18 s and ends the swat
            const SW = KNOCK && this.swAbortAt != null ? [0.15, this.swAbortAt, this.swAbortAt, this.swAbortAt, this.swAbortAt, this.swAbortAt + 0.18]
              : KNOCK ? (this.swStrikeAt == null ? [0.15, Infinity, Infinity, Infinity, Infinity, Infinity] : [0.15, this.swStrikeAt, this.swStrikeAt + 0.10, this.swStrikeAt + 0.20, this.swStrikeAt + 0.20, this.swStrikeAt + 0.30])
              : [0.18, 0.36, 0.46, 0.56, 0.90, 1.00];   // (round 4: hold 0.18 s, round 3 measured 0.07 of the 0.12 s hold as still)
            if (this.swS == null || this.swClock - this.swS >= SW[5] || this.swK == null) {
              // (round 7) after an aborted cock, >= 0.5 s before the next cock on either paw (no cock-lower flicker)
              if (KNOCK && this.swAbortAt != null) this.swWaitUntil = this.swClock + 0.5;
              // (round 9, damian 896da27: bout rhythm) runs of 1-3 swats >= 0.4 s apart, >= 1.0 s of watching between runs and after an abort; the body is
              // root-locked while a run is on (swInRun: no pivot, the lean frozen)
              if (KNOCK && this.swS != null && this.swK != null) {
                if (this.swAbortAt != null) { this.swWaitUntil = this.swClock + 1.0; this.swRunN = 0; this.swInRun = false; }
                else if (this.swStrikeAt != null) { this.swRunN = (this.swRunN ?? 0) + 1;
                  if (this.swRunLen == null) { this.swRuns = (this.swRuns ?? 0) + 1; this.swRunLen = 1 + ((this.swRuns * 2654435761) >>> 0) % 3; }
                  if (this.swRunN >= this.swRunLen) { this.swWaitUntil = this.swClock + 1.0; this.swRunN = 0; this.swRunLen = null; this.swInRun = false; }
                  else this.swWaitUntil = this.swClock + 0.4; } }
              this.swS = this.swClock; this.swHit = null; this.swStrikeAt = null; this.swApexW = null; this.swAbortAt = null;
              const e0 = Math.hypot(this.hp[0][0] - this.toy[0], this.hp[0][2] - this.toy[2]), e1 = Math.hypot(this.hp[1][0] - this.toy[0], this.hp[1][2] - this.toy[2]);
              this.swK = this.tailSide ? (this.tailSide > 0 ? 0 : 1) : Math.abs(e0 - e1) < 0.02 ? (this.swK === 0 ? 1 : 0) : e0 < e1 ? 0 : 1; }
            const ks = this.swK, homeS = this.hp[ks], tt = this.swClock - this.swS, sOut = scl([fwd[2], 0, -fwd[0]], ks === 0 ? 1 : -1);
            const shS = g0[this.legs[this.paws[ks]][0]], shM2 = scl(add(g0[7], g0[11]), 0.5), LfS = 0.97 * this.legLen[ks];
            // (11 cm lateral: at 9 the apex cleared the chest by only 1.8-2.5 cm, at 10.5 coco by 2.6 (its reach ratio 0.45); apex height from the
            // REST shoulder: the live one is the bat crouch)
            // (swatknock round 3: 11.5 cm out / 8.5 cm ahead, round 2 coco apex-out 65 % / ahead 55 %; inside the 12 cm lateral guard)
            let apex = add([shM2[0], 0, shM2[2]], add(scl(sOut, KNOCK ? 0.115 : 0.11), scl(fwd, KNOCK ? 0.085 : 0.06))); apex[1] = 0.42 * this.rest[this.legs[this.paws[ks]][0]][1];
            { const dv = sub(apex, shS), dl = len(dv); if (dl > LfS) apex = add(shS, scl(dv, LfS / dl)); }
            // (swatknock round 6, damian: round 5 strikes on the timeout hit 3-27 % with the toy 5-18 cm short, in-reach ones 52-85 %) a swat only starts
            // its cock when the toy is within the leg's reach + 5 cm of the shoulder or closing on it > 0.15 m/s; otherwise the swat clock waits at 0 and
            // the paw stays home (w 0: the bat clip plays)
            if (KNOCK && tt < 1e-6 + 1 / 60) { const dS = Math.hypot(this.toy[0] - shS[0], this.toy[2] - shS[2]);
              // (no early return: this block sits inside the retarget step, whose IK must still run) holding the clock at 0 keeps the cock at e = 0, i.e.
              // the paw at home with weight 0 and no strike, until the toy is in reach or closing
              // (round 9, damian 896da27) replaces the reach / closing test: a cock starts only after >= 0.1 s with the toy within reach + 5 cm AND with the
              // toy predicted (constant velocity) to stay within reach over the whole cock + hold window (0-0.4 s); not while pivoting
              const tv9 = this.swToyPrev0 && this.swClock > this.swToyPrev0.t ? [(this.toy[0] - this.swToyPrev0.p[0]) / (this.swClock - this.swToyPrev0.t), (this.toy[2] - this.swToyPrev0.p[2]) / (this.swClock - this.swToyPrev0.t)] : [0, 0];
              this.swToyPrev0 = { t: this.swClock, p: [this.toy[0], this.toy[1], this.toy[2]] };
              if (dS <= LfS + 0.05) { if (this.swNearSince == null) this.swNearSince = this.swClock; } else this.swNearSince = null;
              const stays = [0, 0.1, 0.2, 0.3, 0.4].every((u) => Math.hypot(this.toy[0] + tv9[0] * u - shS[0], this.toy[2] + tv9[1] * u - shS[2]) <= LfS);
              const go = this.swNearSince != null && this.swClock - this.swNearSince >= 0.1 && stays && !this.pivoting;
              if (!go || this.swClock < (this.swWaitUntil ?? -1)) { this.swS = this.swClock; this.swWait = (this.swWait ?? 0) + 1; }
              else { if (!this.swInRun) this.swLeanLock = null; this.swInRun = true; } }
            // (swatknock) the toy's floor velocity from the last tick, and the ambush decision
            if (KNOCK) { const tv = this.swToyPrev && this.swClock > this.swToyPrev.t ? [(this.toy[0] - this.swToyPrev.p[0]) / (this.swClock - this.swToyPrev.p[3]), (this.toy[2] - this.swToyPrev.p[2]) / (this.swClock - this.swToyPrev.p[3])] : [0, 0];
              this.swToyPrev = { t: this.swClock, p: [this.toy[0], this.toy[1], this.toy[2], this.swClock] };
              // (round 3, damian: a real cat's cocked paw stays fixed while the body shifts) the apex is latched in WORLD space when the cock ends
              if (tt >= SW[0] && !this.swApexW) this.swApexW = apex.slice();
              if (this.swApexW) apex = this.swApexW.slice();
              // (round 5, damian: hold min 0.15, timeout 0.22 -> nominal airborne 0.40-0.47 s, measured ~0.30-0.40 above 2 cm)
              // (round 8b) decide ONCE: an abort used to be re-decided every tick (swAbortAt = tt), so its 0.18 s lowering never came and the paw hung
              // 8-11 cm up for up to 4 s, sliding with the body (r2 s7 8.8-12.4 s: the 30-60 cm "slips")
              if (this.swStrikeAt == null && this.swAbortAt == null && tt >= 0.15 + 0.15) { let pr = [this.toy[0] + tv[0] * 0.10, 0.015, this.toy[2] + tv[1] * 0.10]; const dv = sub(pr, shS), dl = len(dv), inReach = dl <= LfS;
                if (inReach) { this.swStrikeAt = tt; this.swHit = pr; this.swAmbush = { tt: +tt.toFixed(3), inReach: true }; }
                else if (tt >= 0.15 + 0.22) { this.swAbortAt = tt; this.swAmbush = { tt: +tt.toFixed(3), inReach: false, abort: true }; } } }
            if (tt >= SW[1] && !this.swHit) { let h = [this.toy[0], Math.max(this.toy[1], 0.015), this.toy[2]]; const dv = sub(h, shS), dl = len(dv); if (dl > LfS) h = add(shS, scl(dv, LfS / dl)); this.swHit = h; }
            const hitS = this.swHit ?? [this.toy[0], 0.015, this.toy[2]], dragE = KNOCK ? hitS : add(scl(hitS, 0.5), scl([homeS[0], hitS[1], homeS[2]], 0.5));
            let ps, w;
            // (swatknock: the paw target fully weighted from the cock on, no tremble in the hold: at w 0.5 the bat clip bled into the "hold", 0.07 s still of 0.13)
            if (tt < SW[0]) { const e = smoothstep(tt / SW[0]); ps = add(scl(homeS, 1 - e), scl(apex, e)); w = KNOCK ? e : 0.5 * e; }
            else if (tt < SW[1]) { ps = apex.slice(); if (!KNOCK) ps[1] += 0.002 * Math.sin(2 * Math.PI * 9 * tt); w = KNOCK ? 1 : 0.5; }
            // (round 7) the abort: the cocked paw lowers home over 0.18 s (not a snap), weight falling to 0
            else if (KNOCK && this.swAbortAt != null) { const e = smoothstep(clamp((tt - this.swAbortAt) / 0.18, 0, 1)); ps = add(scl(apex, 1 - e), scl(homeS, e)); w = 1 - e; }
            else if (tt < SW[2]) { const u = clamp((tt - SW[1]) / (SW[2] - SW[1]), 0, 1), a_ = 1 - u, ctl = add(hitS, [0, 0.04, 0]);
              ps = add(add(scl(apex, a_ * a_), scl(ctl, 2 * a_ * u)), scl(hitS, u * u)); w = KNOCK ? 1 : 0.5 + 0.5 * smoothstep(u); }
            else if (tt < SW[3]) { ps = hitS.slice(); w = 1; }
            else if (tt < SW[4]) { const e = smoothstep((tt - SW[3]) / (SW[4] - SW[3])); ps = add(scl(hitS, 1 - e), scl(dragE, e)); ps[1] = 0.015; w = 1; }
            // (swatknock round 4, damian: the 1.5 cm sine bump at 0.5-1 m/s read as a scrape) the set is a straight lift to 4 cm, then the return home
            else if (KNOCK) { const e = clamp((tt - SW[4]) / (SW[5] - SW[4]), 0, 1), up = add(dragE, [0, 0.04, 0]);
              ps = e < 0.5 ? add(dragE, [0, 0.04 * smoothstep(e / 0.5), 0]) : add(scl(up, 1 - smoothstep((e - 0.5) / 0.5)), scl(homeS, smoothstep((e - 0.5) / 0.5))); w = 1 - smoothstep(Math.max(0, (e - 0.5) / 0.5)); }
            else { const e = smoothstep(clamp((tt - SW[4]) / (SW[5] - SW[4]), 0, 1)); ps = add(scl(dragE, 1 - e), scl(homeS, e)); ps[1] += 0.015 * Math.sin(Math.PI * e); w = 1 - e; }
            this.blendTargets[ks] = ps; this.batApex = null;
            // (round 7, damian: the non-swatting fore paw batted with the old clip, 18-40 lifts per run) under swatknock it stays planted;
            // (round 8) on a WORLD point latched when the branch is entered or the paws swap (hp moves with the body: 33-63 cm "slips"), re-latched
            // only if the body has carried home > 0.5 x the leg away (a real step)
            if (KNOCK) { const o = 1 - ks, hO = this.hp[o];
              if (!this.swPinW || this.swPinK !== o || this.swClock - this.swPinT > 0.1 || Math.hypot(this.swPinW[0] - hO[0], this.swPinW[2] - hO[2]) > 0.5 * this.legLen[o]) this.swPinW = hO.slice();
              this.swPinK = o; this.swPinT = this.swClock; this.blendTargets[o] = this.swPinW.slice(); }
            this.batStrike = tt >= SW[2] && tt < SW[3] ? { k: ks, hit: hitS, miss: false } : null;
            // (kim: the retarget blends the target-skeleton paw onto batAim.pt ?? the toy by w; a null pt during the cock / hold dragged the
            // apex to the toy: apex 4-6 cm, rarely clear of the chest) pt = the swat target in every phase
            this.batAim = { k: ks, w, pt: ps.slice() };
            // swat phase report (kim: the brain's bat-exit latch and the wand's trap read it; only set with the leg mode on)
            { const nm = ['cock', 'hold', 'strike', 'press', 'drag', 'set'], pi = SW.findIndex((x) => tt < x); this.swPhase = { phase: this.legOpt.has("swatknock") && tt < 1e-6 ? "wait" : nm[pi < 0 ? 5 : pi], left_s: Number.isFinite(SW[5]) ? +(SW[5] - tt).toFixed(3) : null, k: ks }; }
            this.swDbg = { reachRatio: +(len(sub(apex, shS)) / LfS).toFixed(3), tt: +tt.toFixed(3), k: ks, amb: KNOCK && this.swAbortAt != null ? 2 : KNOCK && this.swStrikeAt != null ? (this.swAmbush?.inReach ? 1 : 0) : null, apex: apex.map((x) => +x.toFixed(3)), reachClamp: len(sub(add([shM2[0], 0, shM2[2]], add(scl(sOut, 0.11), scl(fwd, 0.06))), shS)) > LfS };
          } else {
          const up = peak ? add(home, add(add(scl(fwd, 0.05), scl(sideO, 0.04)), [0, 0.18, 0])) : add(home, add(scl(fwd, 0.05), [0, 0.16, 0]));   // wind-up: paw raised high and a little forward, then it
          // comes DOWN onto the toy (damian passes 9-10: legible on camera)
          // a MISS (the brain aims reach_target off the toy and keeps look_target on it; tim): the paw lands on the missed
          // spot and sweeps on ~4 cm past it (follow-through, the way the strike was going) before it returns, so the miss
          // reads as a miss and not a short swing
          const mv = this.lookT ? [hit[0] - this.lookT[0], 0, hit[2] - this.lookT[2]] : [0, 0, 0], ml = len(mv);
          const over = ml > 0.02 ? scl(mv, 0.04 / ml) : null, hitEnd = over ? add(hit, over) : hit;
          let p;
          if (this.strike) {
            // strike swipe, absolute times (0.7 s): anticipation 0.15 s (paw ~7 cm up, a little back) -> cocked 0.08 s -> a
            // 0.12 s arc that comes DOWN and in onto the toy -> touch 0.08 s -> recover 0.27 s (tim's audit: the old wind-up rose
            // 14-20 cm for ~30% of the cycle and read as a dog's paw-raise)
            const T_ = 0.7, tt = this.actT % T_, sn = Math.floor(this.actT / T_);
            if (this.batSwipeS !== sn) { this.batSwipeS = sn; this.batK = this.tailSide ? (this.tailSide > 0 ? 0 : 1) : this.batK; }
            // (pass 3: a ~10 cm cock a little OUTWARD, then a sideways sweep across the toy, ending ~5 cm past it toward the midline)
            const sideK = scl([fwd[2], 0, -fwd[0]], k === 0 ? 1 : -1);   // outward for this fore paw (+x side = left paw)
            const cock = add(home, add(add(scl(fwd, -0.01), scl(sideK, 0.05)), [0, 0.10, 0])), ctrl = add(hit, add(scl(sideK, 0.04), [0, 0.06, 0]));
            if (tt < 0.15) { const e = smoothstep(tt / 0.15); p = add(scl(home, 1 - e), scl(cock, e)); }
            else if (tt < 0.23) p = cock.slice();
            else if (tt < 0.35) { const u = clamp((tt - 0.23) / 0.12, 0, 1), a_ = 1 - u; p = add(add(scl(cock, a_ * a_), scl(ctrl, 2 * a_ * u)), scl(hit, u * u)); }
            else if (tt < 0.43) { const e = smoothstep((tt - 0.35) / 0.08), sweep = over ? hitEnd : add(hit, scl(sideK, -0.05)); p = add(scl(hit, 1 - e), scl(sweep, e)); }
            else { const e = smoothstep((tt - 0.43) / 0.27), from_ = over ? hitEnd : add(hit, scl(sideK, -0.05)); p = add(scl(from_, 1 - e), scl(home, e)); p[1] += 0.02 * Math.sin(Math.PI * e); }
            const envS = tt < 0.15 ? 0 : tt < 0.3 ? smoothstep((tt - 0.15) / 0.15) : tt < 0.43 ? 1 : 1 - smoothstep((tt - 0.43) / 0.27);
            this.blendTargets[k] = p; this.batStrike = tt >= 0.35 && tt < 0.43 ? { k, hit, miss: !!over } : null;
            this.batAim = { k, w: envS, pt: over && tt >= 0.35 ? (tt < 0.43 ? p.slice() : hitEnd.slice()) : null };
          } else if (peak) {
            // phases of the 1.29x longer cycle: raise 0.23, HOLD 0.225 (apex, a 4 mm tremble), strike 0.195, contact 0.08, return 0.27
            if (f < 0.23) p = add(scl(home, 1 - smoothstep(f / 0.23)), scl(up, smoothstep(f / 0.23)));
            else if (f < 0.455) { p = up.slice(); p[1] += 0.004 * Math.sin(2 * Math.PI * 9 * this.actT); }
            else if (f < 0.65) { const e = smoothstep((f - 0.455) / 0.195); p = add(scl(up, 1 - e), scl(hit, e)); }
            else if (f < 0.73) { const e = smoothstep((f - 0.65) / 0.08); p = add(scl(hit, 1 - e), scl(hitEnd, e)); }
            else { const e = smoothstep((f - 0.73) / 0.27); p = add(scl(hitEnd, 1 - e), scl(home, e)); p[1] += 0.04 * Math.sin(Math.PI * e); }
          } else
          if (f < 0.3) p = add(scl(home, 1 - smoothstep(f / 0.3)), scl(up, smoothstep(f / 0.3)));
          else if (f < 0.55) { const e = smoothstep((f - 0.3) / 0.25); p = add(scl(up, 1 - e), scl(hit, e)); }
          else if (f < 0.65) { const e = smoothstep((f - 0.55) / 0.1); p = add(scl(hit, 1 - e), scl(hitEnd, e)); }
          else { const e = smoothstep((f - 0.65) / 0.35); p = add(scl(hitEnd, 1 - e), scl(home, e)); p[1] += 0.04 * Math.sin(Math.PI * e); }
          if (!this.strike) {
          const c0 = peak ? 0.65 : 0.55, c1 = peak ? 0.73 : 0.65;
          // ?legs=batfront (kim 2026-11-20, jason / tim's batpeak-off kit: the default apex sat BEHIND the head, r2 ~5 cm, coco ~12 cm, so the
          // paw hid at the peak): the retarget aims the swiping paw, on the TARGET skeleton, at a point in front of its own face and
          // outward during the raise / hold, handing over to the strike's aim as it comes down (a canonical-space apex barely moved it:
          // the girdle mapping leaves the target head far ahead of the canonical one)
          this.batApex = this.legOpt.has("batfront") ? { k, w: peak ? (f < 0.23 ? smoothstep(f / 0.23) : f < 0.455 ? 1 : f < 0.56 ? 1 - smoothstep((f - 0.455) / 0.105) : 0)
            : (f < 0.3 ? smoothstep(f / 0.3) : f < 0.42 ? 1 - smoothstep((f - 0.3) / 0.12) : 0) } : null;
          const envP = !peak ? env : f < 0.23 ? 0 : f < 0.65 ? smoothstep((f - 0.23) / 0.42) : f < 0.73 ? 1 : 1 - smoothstep((f - 0.73) / 0.27);
          this.blendTargets[k] = p; this.batStrike = f >= c0 && f < c1 ? { k, hit, miss: !!over } : null;
          this.batAim = { k, w: envP, pt: over && f >= c0 ? (f < c1 ? p.slice() : hitEnd.slice()) : null };   // (hits: the toy itself)
          }
          }   // (end of the non-swatslow bat)
        } else {
          const k = n % 2;
          const lift = 0.11 * Math.sin(Math.PI * f) ** 0.7, reach = 0.10 * Math.sin(Math.PI * clamp((f - 0.15) / 0.7, 0, 1)) ** 2;
          this.blendTargets[k] = add(this.blendTargets[k], add(scl(fwd, reach), [0, lift, 0]));
        }
      }
    }
    if (!["pounce_wiggle", "bat", "crouch_watch", "bat_sit", "pin"].includes(this.action) || !(this.actPhase === "hold" || this.actPhase === "swap")) { this.hp = null; this.pinS = null; this.tapK = null; }
    if (this.action !== "pounce_wiggle" || !(this.actPhase === "hold" || this.actPhase === "swap")) {
      // ?legs=swayrel (tim 2026-11-27, jason: the wiggle -> bat switch dropped the rump sway in one frame, a 3.8 cm root step): the last sway
      // angle eases out over 0.1 s instead (0.2 s added hind-paw slide: PLAY skating +0.15 pt; kim)
      if (this.wigSway && this.legOpt.has("swayrel")) this.wigRel = { a: this.wigSway.a, pivot: this.wigSway.pivot, t: 0 };
      this.wigSway = null;
    } else this.wigRel = null;
    if (!this.wigSway && this.wigRel) { this.wigRel.t += DT; const e = 1 - smoothstep(clamp(this.wigRel.t / 0.1, 0, 1));
      if (e <= 0) this.wigRel = null; else { const R = qyaw(this.wigRel.a * e), pv = this.wigRel.pivot; aRoot = add(pv, qrot(R, sub(aRoot, pv))); aLocal[0] = qmul(R, aLocal[0]); } }
    if (this.action !== "pin" || !(this.actPhase === "hold" || this.actPhase === "swap")) this.pinPose = null;
    if (this.action !== "bat_sit" || !(this.actPhase === "hold" || this.actPhase === "swap")) this.sitPitch = null;
    if (this.sitPitch) {   // (strike seated tap) pitch the pose nose-down about the hips; the planted paws stay by IK
      const R_ = qexp(scl(this.sitPitch.axis, this.sitPitch.a)), pv = this.sitPitch.pivot;
      aLocal[0] = qmul(R_, aLocal[0]); aRoot = add(pv, qrot(R_, sub(aRoot, pv)));
    }
    if (this.pinPose) {   // (strike pin) chest down / rump up: pitch the pose nose-down ~12 deg and lift the root a little
      aLocal[0] = qmul(qexp(scl(this.pinPose.axis, 0.21 * this.pinPose.e)), aLocal[0]); aRoot = add(aRoot, [0, 0.015 * this.pinPose.e, 0]);
    }
    if (this.wigSway) {   // (strike) yaw the action pose about the shoulders: the rump swings, head and forepaws stay
      const R = qyaw(this.wigSway.a), pv = this.wigSway.pivot;
      aRoot = add(pv, qrot(R, sub(aRoot, pv))); aLocal[0] = qmul(R, aLocal[0]);
    }
    if (!["bat", "bat_sit"].includes(this.action) || !this.toy || !(this.actPhase === "hold" || this.actPhase === "swap")) { this.batLeanT = null; this.batAim = null; this.strikeDbg = null; this.batApex = null; this.swInRun = false; this.swRunN = 0; this.swRunLen = null; this.swNearSince = null; this.swDbg = null; this.swS = null; this.swK = null; this.swHit = null; this.swPhase = null; }
    { const tgtL = this.batLeanT ?? [0, 0, 0], a = 1 - Math.exp(-DT / 0.15);         // (see bat: lean into the swat)
      this.batLean = add(this.batLean ?? [0, 0, 0], scl(sub(tgtL, this.batLean ?? [0, 0, 0]), a));
      if (len(this.batLean) > 1e-4) aRoot = add(aRoot, scl(this.batLean, smoothstep(this.actW))); else this.batLean = null; }
    for (let j = 0; j < this.J; j++) if (!this.tail.includes(j)) local[j] = qslerp(local[j], aLocal[j], w);
    return add(scl(root, 1 - w), scl(aRoot, w));
  }

  gaitWeight() {
    const u = this.locoU ?? Math.hypot(this.sim.vel[0], this.sim.vel[2]);
    if (this.stalk) return smoothstep((u - 0.03) / 0.06) * this.stateW[0];   // creeping stalk: footfalls at low speed too
    return smoothstep((u - 0.08) / 0.12) * this.stateW[0];      // walk and half-bound gallop both use the layer
  }

  pose(dt) {
    const A = this.db.A, i = this.i, J = this.J;
    const local = new Array(J);
    for (let j = 0; j < J; j++) local[j] = qmul(qexp([this.offRot[j * 3], this.offRot[j * 3 + 1], this.offRot[j * 3 + 2]]), this.dbLocal(i, j));
    const pel = [0, 1, 2].map((d) => A.pel_pos[i * 3 + d] + this.offPel[d]);
    const cy = qyaw(this.charYaw);
    local[0] = qmul(cy, local[0]);
    let root = add(this.charPos, qrot(cy, pel));
    // style (standing only)
    for (const j in this.style) local[j] = qmul(qexp(scl(this.style[j], this.stateW[0])), local[j]);
    // stride widening about the mean locomotion pose
    const wg = this.gaitWeight();
    // ?legs=catstance (kim 2026-11-23, jack's pose comparison vs r2's Lab4D-fitted frames; sadie #21 "low-rider", the visible leg
    // under the belly halved): the MANN dog clips carry the torso level / nose-down (pelvis -> chest -2..-1 deg) where the real cat
    // holds the chest up (+11 standing, +3.5 walking): spine1 pitches the front up CAT_LIFT (stand) / CAT_LIFT_W (walk), the hips
    // stay, the foreleg IK re-plants the front paws (r2's short forelegs cap the stand lift at ~+8 deg). Hind half: footIk's hind
    // targets a constant CAT_HIND forward (below)
    if (this.legOpt.has("catstance") && !this.stalk) {
      const th = (CAT_LIFT * (1 - wg) + CAT_LIFT_W * wg) * Math.PI / 180 * this.stateW[0];
      local[1] = qmul(qexp([-th, 0, 0]), local[1]);
    }

    if (wg > 0) for (const j in this.locoMean) { const m = this.locoMean[j]; const d = qlog(qmul(local[j], qinv(m))); local[j] = qmul(qexp(scl(d, 1 + 0.25 * wg)), m); }
    const gb = (this.gait.params.gallop ?? 0) * wg;          // gallop spine: flexed at hind touchdown
    if (gb > 0) {   // flex (hump, +x per joint) at hind touchdown; pelvis counter-rotated so the chest stays level
      const a = (5 * Math.PI / 180) * gb * Math.cos(2 * Math.PI * this.gait.params.phase);
      for (const j of [2, 3, 4, 5]) local[j] = qmul(qexp([a, 0, 0]), local[j]);
      const cy = qyaw(this.charYaw);
      local[0] = qmul(qmul(cy, qmul(qexp([-2 * a, 0, 0]), qinv(cy))), local[0]);
    }
    // the stalk / gait lowering (this.drop, ~7.5 cm while creeping) lives in footIk, which runs only at actW 0: an action
    // starting from a creep blended from the UN-lowered MM root, a +6.6 cm hop in two frames at every crouch_watch / wiggle
    // entry and the matching drop at its end (tim's PLAY pops; kim 2026-11-19). Keep the MM side of the blend lowered by the
    // held drop (its spring resumes from the same value when footIk runs again)
    // (jack's review) only the ENTRY needs the held value; from hold on the drop eases to 0 (footIk's spring, needH 0 while the
    // body is frozen), so a long sit entered from a creep doesn't blend out toward a standing frame lowered by a stale 7 cm
    if (this.action && !["pre", "enter"].includes(this.actPhase)) {
      const x = [this.drop], v = [this.dropV ?? 0]; decaySpring(x, v, 0.25, dt); this.drop = x[0]; this.dropV = v[0];
      const xp = [this.pitchDrop ?? 0], vp = [this.pitchDropV ?? 0]; decaySpring(xp, vp, 0.25, dt); this.pitchDrop = xp[0]; this.pitchDropV = vp[0];
    }
    if (this.action && this.actW > 0 && !(this.interW > 0) && this.drop > 0) root = [root[0], root[1] - this.drop, root[2]];
    root = this.actionPose(local, root);
    // crouch -> creep: hold the body in the crouch band (<= crouch height + 1.5 cm) until the creep is under way (> 0.1 m/s,
    // where the gait-weighted stalk lowering is on), then ease out over 0.5 s (2.5 s at most). The post blend headed for
    // MM's standing frame (up to 0.23 m); a fixed 0.7 s hold released before the lowering took over (bump to 0.20 m)
    if (this.creepLow) {
      const C = this.creepLow; C.t += dt; if (len(this.sim.vel) > 0.1) C.go = (C.go ?? 0) + dt;
      if (C.y == null || !this.stalk || (C.go ?? 0) > 0.5 || C.t > 2.5) this.creepLow = null;
      else { const w = 1 - smoothstep(clamp((C.go ?? 0) / 0.5, 0, 1)), cap = C.y + 0.015;
        if (root[1] > cap) root = [root[0], root[1] - (root[1] - cap) * w, root[2]]; }
    }
    // (?legs=reachup) a reach started from a bat hold kept the bat's batAim / batApex (cleared only while an action runs), and the retarget pulled that
    // paw to the toy on the floor mid-rear (one paw up): a reach owns both forepaws
    if (this.jump?.reach) { this.batAim = null; this.batApex = null; this.batLeanT = null; }
    root = this.interactionPose(local, root);
    // actions carry their own head pose: the carriage fades out as the action weight rises (actW 0.3 -> 0.7); a hard
    // actW < 0.5 switch snapped the head/neck in one frame at every sit / loaf entry and stand-up
    const hcg = 1 - smoothstep(clamp((this.actW - 0.05) / 0.9, 0, 1));   // (over the whole blend: a 0.3-0.7 window was ~0.12 s of a 0.3 s pre)
    if (hcg > 1e-3) this.headCarriage(local, root, hcg);
    if (this.legOpt.has("headyawcap") && hcg > 1e-3) this.headYawCap(local, root, hcg);
    this.lookAtToy(local, root, dt);
    if (this.legOpt.has("headbend")) this.headBend(local, root, dt);   // (after the look-at: it clears the head the cat shows)
    this.breathe(local);
    this.tailLayer(local, dt, root);
    let { gp, gr } = fk(local, root, this.off, this.parents);
    // ?legs=undip (default since 2026-11-21 per jason; -undip turns it off) (kim, jason / tim st_3: "head on the floor, rump high" mid-stalk): under a stalk the MM search sometimes
    // lands on the MANN dog's nose-to-ground sniffing walks (D1_047z / D1_ex06), and the stalk's own lowering stacks on them (chest
    // 4 cm, head 4 cm). Pose-only (the sim / clip choice are untouched): the frame's spine pitch beyond undip_deg (8; 15 left 42 % of the dives) nose-down is
    // rotated out about the pelvis, then a head still below the shoulders is lifted to their height at the neck; foot IK re-plants
    // ?legs=undipwalk (kim 2026-11-23, sadie's walk-off "sprawl / stretch as it leaves", 3 rounds; tim's capsule proxy: motion, not
    // skinning): the slow turn-first walk-off (speed ramped in while lining up) matches the MANN dog's slow nose-to-ground sniff walks
    // (D1_ex03 / ex05 / ex06): neck dropped forward, hind legs trailing. The same undip while turn_first is set (pose-only), with a
    // walk-sized spine cap (15 deg: plain walks carry 10-13) and the head kept >= UNDIP_HEAD above the shoulders
    this.walkOffW = (this.walkOffW ?? 0) + ((this.legOpt.has("undipwalk") && this.turnFirst && !this.stalk ? 1 : 0) - (this.walkOffW ?? 0)) * (1 - Math.exp(-dt / 0.3));
    if (this.legOpt.has("undip") && this.actW <= 0 && !(this.interW > 0) && Math.max(this.stalkW ?? 0, this.walkOffW) > 0.01) {
      const walkOnly = this.walkOffW > (this.stalkW ?? 0);
      const w = clamp(Math.max(this.stalkW ?? 0, this.walkOffW), 0, 1), J_ = this.db.hdr.joints, ci = this.chestJ ?? (this.chestJ = J_.indexOf("chest"));
      const hi = this.headJ2 ?? (this.headJ2 = J_.indexOf("head")), ni = this.neckJ2 ?? (this.neckJ2 = J_.indexOf("neck"));
      const shI = this.shJ2 ?? (this.shJ2 = [J_.indexOf("fl_shoulder"), J_.indexOf("fr_shoulder")]);
      { const P0 = gp[0], Cc = gp[ci], hz = Math.hypot(Cc[0] - P0[0], Cc[2] - P0[2]), ang = Math.atan2(P0[1] - Cc[1], hz), maxA = (walkOnly ? 15 : (this.undipDeg ?? 8)) * Math.PI / 180;
        if (hz > 1e-4 && ang > maxA) {
          const axis = unit(cross([0, 1, 0], [(Cc[0] - P0[0]) / hz, 0, (Cc[2] - P0[2]) / hz])), d = (ang - maxA) * w;
          const L0 = local[0]; local[0] = qmul(qexp(scl(axis, d)), L0); const yA = fk(local, root, this.off, this.parents).gp[ci][1];
          local[0] = qmul(qexp(scl(axis, -d)), L0); const yB = fk(local, root, this.off, this.parents).gp[ci][1];
          local[0] = qmul(qexp(scl(axis, yA > yB ? d : -d)), L0);
          ({ gp, gr } = fk(local, root, this.off, this.parents));
        } }
      { const shY = 0.5 * (gp[shI[0]][1] + gp[shI[1]][1]) + (walkOnly ? UNDIP_HEAD : 0), dy = (shY - gp[hi][1]) * w;
        if (dy > 1e-3 && ni >= 0) {
          const nk = gp[ni], hd = gp[hi], lenNH = len(sub(hd, nk)) || 0.05, f = [hd[0] - nk[0], 0, hd[2] - nk[2]], fl = Math.hypot(f[0], f[2]) || 1e-6;
          const axis = unit(cross([0, 1, 0], [f[0] / fl, 0, f[2] / fl])), d = Math.min(Math.asin(clamp(dy / (lenNH + 0.03), 0, 0.9)), 0.8);
          const g = gr, base = qinv(g[this.parents[ni]]);
          local[ni] = qmul(base, qmul(qexp(scl(axis, d)), g[ni])); const yA = fk(local, root, this.off, this.parents).gp[hi][1];
          local[ni] = qmul(base, qmul(qexp(scl(axis, -d)), g[ni])); const yB = fk(local, root, this.off, this.parents).gp[hi][1];
          local[ni] = qmul(base, qmul(qexp(scl(axis, yA > yB ? d : -d)), g[ni]));
          ({ gp, gr } = fk(local, root, this.off, this.parents));
        } }
    }
    if (this.interW <= 0) ({ gp, gr } = this.tailFloor(local, gp, gr, root));
    if (this.interW > 0 && !((this.inter === "release" || this.inter === "jprep") && this.blendTargets)) { /* held / falling / landing: pose owns the legs */ }
    else if (this.interW > 0) {                 // release / jump prep: stepping, then planted paws
      const fwd = qrot(qyaw(this.charYaw), [0, 0, 1]);
      for (let k = 0; k < 4; k++) {
        legSolve(local, gp, gr, this.off, this.parents, this.legs[this.paws[k]], this.blendTargets[k], fwd, SIDE[k]);
        ({ gp, gr } = fk(local, root, this.off, this.parents));
      }
    }
    // (realsit: footIk also runs during the real-sit crossfades, so its plant holds the paws while the held pose and MM's real sit blend)
    else if (this.actW <= 0 || (this.rsW ?? 0) > 0) ({ gp, gr, root } = this.footIk(local, gp, gr, root, dt, wg));
    else if (this.blendTargets) {
      const fwd = qrot(qyaw(this.charYaw), [0, 0, 1]);
      for (let k = 0; k < 4; k++) {
        legSolve(local, gp, gr, this.off, this.parents, this.legs[this.paws[k]], this.blendTargets[k], fwd, SIDE[k]);
        ({ gp, gr } = fk(local, root, this.off, this.parents));
      }
      this.locks = [null, null, null, null]; this.lockW = [0, 0, 0, 0];
    }
    this.lastPaws = this.paws.map((p) => gp[p].slice());
    // body capsule (see ctl.setObstacles) in WORLD height: on a perch the pose is relative to the seat, so a seated cat looked
    // like it was inside the sofa box and was pushed 43 cm off the seat (tim's sofa hop)
    this.lastBody = [gp[25] ?? gp[0], gp[0], gp[6], gp[16]].map((p) => [p[0], p[1] + this.supportY, p[2]]);
    if (this.obsPC && this.snChain) { const sp = this.snoutPt(gp, gr); this.snoutOff = [sp[0] - this.charPos[0], sp[2] - this.charPos[2]]; } else this.snoutOff = null;
    if (this.supportY !== 0) {                 // stand on the current surface (floor, sofa, shelf...)
      root = [root[0], root[1] + this.supportY, root[2]];
      gp = gp.map((p) => [p[0], p[1] + this.supportY, p[2]]);
    }
    return { root, local, gp };
  }

  // play: head + neck track the toy (yaw +-70 deg, pitch +-45, split 40/60 neck/head, spring-smoothed)
  lookAtToy(local, root, dt) {
    const on = this.toy && !this.inter ? 1 : 0;
    this.lookW = (this.lookW ?? 0) + (on - (this.lookW ?? 0)) * (1 - Math.exp(-dt / 0.25));
    if (this.lookW < 0.01) return;
    const { gp, gr } = fk(local, root, this.off, this.parents);
    let yawE = 0, pitE = 0;
    if (this.toy) {
      const d = sub(this.toy, [gp[16][0], gp[16][1] - this.supportY, gp[16][2]]);
      const hf = qrot(gr[16], [0, 0, 1]);
      yawE = clamp(wrap(Math.atan2(d[0], d[2]) - Math.atan2(hf[0], hf[2])), -1.22, 1.22);
      // retarget.look_pitch_min (deg, opt-in; damian / tim lc3: "nose to the floor"): the face aims no lower than this, the
      // eyes do the rest (a toy 0.3 m ahead on the floor asked the head for -40 deg; a watching cat holds it near level)
      // (strike seated tap, tim / R8_01: head up and back, the paw strikes in open space in front of the chest, not under the nose)
      // ?legs=headcap (kim 2026-11-20, jason / jack: the "flat, faceless head" in play side views is partly the head pitching nose-down
      // at floor targets, showing the crown and ears): the look-at aims no lower than headcap_deg (27) and the face is held there (below)
      const capA = this.legOpt.has("headcap") ? -(this.headCapDeg ?? 27) * Math.PI / 180 : -Infinity;
      const pMin = Math.max(this.strike && this.action === "bat_sit" ? -0.35 : this.lookPitchMin ?? -Infinity, capA);
      const want = Math.max(Math.atan2(d[1], Math.hypot(d[0], d[2]) + 1e-6), pMin);
      pitE = clamp(want - Math.atan2(hf[1], Math.hypot(hf[0], hf[2])), -0.8, 0.8);
    }
    for (const [tgt, cur] of [[yawE, "lkY"], [pitE, "lkP"]]) {
      const x = [(this[cur] ?? 0) - tgt], v = [this[cur + "v"] ?? 0]; decaySpring(x, v, 0.12, dt);
      this[cur] = x[0] + tgt; this[cur + "v"] = v[0];
    }
    let g = gr;
    for (const [j, share] of [[15, 0.4], [16, 0.6]]) {
      ({ gr: g } = fk(local, root, this.off, this.parents));
      const fwdj = qrot(g[j], [0, 0, 1]), axis = unit(cross([0, 1, 0], [fwdj[0], 0, fwdj[2]]));
      const R = qmul(qexp(scl(axis, -this.lkP * share * this.lookW)), qexp([0, this.lkY * share * this.lookW, 0]));
      local[j] = qmul(qinv(g[this.parents[j]]), qmul(R, g[j]));
    }
    // headcap: the base play poses (crouch / bat) already pitch the head down, so after the look-at the face itself is raised to the
    // cap (head joint only, faded with the look weight); the overlay eyes keep looking at the toy
    if (this.toy && this.legOpt.has("headcap")) {
      const capA = -(this.headCapDeg ?? 27) * Math.PI / 180, { gr: g2 } = fk(local, root, this.off, this.parents);
      const hf = qrot(g2[16], [0, 0, 1]), p = Math.atan2(hf[1], Math.hypot(hf[0], hf[2]));
      if (p < capA) {
        const axis = unit(cross([0, 1, 0], [hf[0], 0, hf[2]])), R = qexp(scl(axis, -(capA - p) * this.lookW));
        local[16] = qmul(qinv(g2[this.parents[16]]), qmul(R, g2[16]));
      }
    }
  }

  // ?legs=headyawcap (kim 2026-11-23, sadie #37 / jack "floating eyes": MANN D1_ex03_KAN02_013 turns the dog's head 85-90 deg to the side
  // mid-walk; coco's face geometry showed it as a ~130 deg swing): while walking, the clip's head facing (head -> jaw, horizontal) is
  // held within HYC_DEG of the body (pelvis -> chest); the excess is rotated back about the vertical, 60 % at the neck, 40 % at the head.
  // Faded in with speed (0.04 -> 0.12 m/s canonical; a 0.15 m/s world walk is ~0.17 canonical). micro.js lookwalk adds its look-at offset after this, so the two compose.
  // ?legs=headbend (tim 2026-11-27, jason / kim: pose-only face clearance, no root push; coco's head went into the speaker / sofa):
  // the cat's own snout point (snoutPt) is tested against the colliders (obsHB: canonical, padded hbM, default 10 cm). Inside one ->
  // the smallest neck + head yaw (<= 60 deg) and / or pitch-up (<= 26 deg) that clears it is the target, split 40 / 60 neck / head
  // (as lookAtToy), spring-smoothed (0.15 s half-life). Cost: one root -> head chain FK per step plus <= HB_TRIALS cheap trials
  // (warm-started from the last target; a search that runs out keeps the last target and resumes next step)
  hbBase(local, root) {   // the canonical root -> head chain only
    const P = this.hbPath ??= (() => { const a = []; for (let j = 16; j >= 0; j = this.parents[j]) a.unshift(j); return a; })();
    const gp = [], gr = [];
    for (const j of P) { const p = this.parents[j]; if (p < 0) { gr[j] = local[j]; gp[j] = root.slice(); } else { gr[j] = qmul(gr[p], local[j]); gp[j] = add(gp[p], qrot(gr[p], this.off[j])); } }
    return { gp, gr };
  }
  hbTry(B, Y, P) {        // the chain with the neck (40 %) then the head (60 %) turned by yaw Y and pitch-up P
    const gr = B.gr.slice(), gp = B.gp.slice(), p15 = this.parents[15];
    const turn = (G, sh) => { const f = qrot(G, [0, 0, 1]), ax = unit(cross([0, 1, 0], [f[0], 0, f[2]])); return qmul(qmul(qexp([0, Y * sh, 0]), qexp(scl(ax, -P * sh))), G); };
    gr[15] = turn(B.gr[15], 0.4);
    gr[16] = turn(qmul(gr[15], qmul(qinv(B.gr[15]), B.gr[16])), 0.6); gp[16] = add(gp[15], qrot(gr[15], this.off[16]));
    return { gp, gr, l15: qmul(qinv(B.gr[p15]), gr[15]), l16: qmul(qinv(gr[15]), gr[16]) };
  }
  snoutPt(gp, gr) {       // this cat's snout in canonical units: its own chain pelvis -> head (core.snChain) on the canonical globals
    let p = gp[0], G = null;
    for (const [i, J] of this.snChain.entries()) { if (i > 0) p = add(p, qrot(G, J.off)); G = J.c >= 0 && gr[J.c] ? qmul(gr[J.c], J.R) : G; }
    let nz = add(p, qrot(G, this.snTip));
    // (kim 2026-11-27) the retarget's hind drop and its whole-body forward tilt about the hip (short forelegs in a sit: ~15 deg, the
    // snout 4 cm forward and 5 cm down) act after this pose; last step's values (the tilt moves <= 0.03 rad per frame)
    const RT = this.retTilt;
    if (RT) { if (RT.dropY) nz = [nz[0], nz[1] - RT.dropY, nz[2]]; if (RT.q && RT.hip) nz = add(RT.hip, qrot(RT.q, sub(nz, RT.hip))); }
    return nz;
  }
  hbHit(T) {
    const O = this.obsHB, M = this.hbM ?? 0.03;
    const nz = this.snChain ? this.snoutPt(T.gp, T.gr) : add(T.gp[16], scl(qrot(T.gr[16], this.faceVec), this.hcLen ?? 0.1)), y = nz[1] + this.supportY;
    for (const o of O) {
      if (this.supportY > 0.02 && this.charPos[0] > o.min[0] && this.charPos[0] < o.max[0] && this.charPos[2] > o.min[2] && this.charPos[2] < o.max[2]) continue;   // its perch
      if (y > o.max[1] + M || (o.min[1] > 0.02 && y < o.min[1] - M)) continue;   // (a sniffing snout below the floor is still in a floor box)
      if (nz[0] > o.min[0] - M && nz[0] < o.max[0] + M && nz[2] > o.min[2] - M && nz[2] < o.max[2] + M) return true;
    }
    return false;
  }
  headBend(local, root, dt) {
    let tY = this.hbTY ?? 0, tP = this.hbTP ?? 0, B = null;
    if (this.obsHB?.length && (this.snChain || this.faceVec) && !this.inter && !this.jump) {
      B = this.hbBase(local, root);
      if (!this.hbHit(B)) { tY = 0; tP = 0; this.hbCur = 0; }
      else {
        const C = this.hbCands ??= (() => { const c = []; for (const P of [0, 0.15, 0.3, 0.45]) for (const Y of [0, 0.17, 0.35, 0.52, 0.7, 0.87, 1.05]) for (const sg of Y ? [1, -1] : [1]) if (Y || P) c.push([sg * Y, P, Y + 1.5 * P]); return c.sort((a, b) => a[2] - b[2]); })();
        const clear = (Y, P) => !this.hbHit(this.hbTry(B, Y, P));
        let found = null;
        if ((tY || tP) && clear(tY, tP)) {   // warm start: the last target, relaxed one step toward zero when that is still clear
          found = [tY, tP]; const rY = Math.sign(tY) * Math.max(0, Math.abs(tY) - 0.175), rP = Math.max(0, tP - 0.15);
          if (rY !== tY && (rY || tP) && clear(rY, tP)) found = [rY, tP]; else if (rP !== tP && (tY || rP) && clear(tY, rP)) found = [tY, rP];
        } else {
          const side = (this.hbY ?? 0) < 0 ? -1 : 1;   // the side it is already turning to first
          for (let k = 0; k < (this.hbTrials ?? HB_TRIALS); k++) { const [Y, P] = C[(this.hbCur ?? 0) % C.length]; this.hbCur = ((this.hbCur ?? 0) + 1) % C.length; if (clear(side * Y, P)) { found = [side * Y, P]; this.hbCur = 0; break; } }
        }
        if (found) [tY, tP] = found;
      }
    } else { tY = 0; tP = 0; }
    this.hbTY = tY; this.hbTP = tP;
    for (const [tgt, cur] of [[tY, "hbY"], [tP, "hbP"]]) {
      const x = [(this[cur] ?? 0) - tgt], v = [this[cur + "v"] ?? 0]; decaySpring(x, v, 0.15, dt);
      this[cur] = x[0] + tgt; this[cur + "v"] = v[0];
    }
    if (Math.abs(this.hbY) + Math.abs(this.hbP) < 1e-4) return;
    const T = this.hbTry(B ?? this.hbBase(local, root), this.hbY, this.hbP); local[15] = T.l15; local[16] = T.l16;
  }

  headYawCap(local, root, gain = 1) {
    const speed = this.locoU ?? Math.hypot(this.sim.vel[0], this.sim.vel[2]);
    // (also fully on while sitpause's pause holds: tim / jack cocositpause2, the stand-to-sit clip D1_047z_KAN01_003_mirror whipped the face
    // ~100 deg toward the camera in 0.13 s at pause speeds, where the speed fade had the cap off)
    let w = gain * Math.max(smoothstep(clamp((speed - 0.04) / 0.08, 0, 1)), this.pausePlant ? 1 : 0) * this.stateW[0];
    // (hycrate release, kim 2026-12-19, sweep stop2: at a stop the speed fade dropped the cap at once and the head snapped back to the clip's yaw,
    // 682 deg/s vs 406 without hycrate) while hycrate still holds the face off the clip's yaw, the limiter keeps running at a token weight until it
    // has caught up, then forgets its state as before
    if (w < 1e-3 && this.legOpt.has("hycrate") && !this.pausePlant && this.hycWalkLast != null) w = 1e-3;
    else if (w < 1e-3) { if (this.legOpt.has("hycrate")) this.hycWalkLast = null; return; }
    const cap = HYC_DEG * Math.PI / 180;
    for (const [j, share] of [[15, 0.6], [16, 1.0]]) {
      const { gp, gr } = fk(local, root, this.off, this.parents);
      const f = this.faceVec ? qrot(gr[16], this.faceVec) : sub(gp[32], gp[16]), b = sub(gp[6], gp[0]); if (Math.hypot(f[0], f[2]) < 1e-3 || Math.hypot(b[0], b[2]) < 1e-3) return;
      let d = Math.atan2(f[0], f[2]) - Math.atan2(b[0], b[2]); d = Math.atan2(Math.sin(d), Math.cos(d));
      // (near +-180 deg, a clip head turned almost fully back, the sign flips frame to frame and the cap turned the face the other way for a
      // tick: tim's headyaw kit, coco 162 deg at 11.37 s, r2 171 deg. Beyond 150 deg the side the head was on last is kept)
      if (Math.abs(d) > 150 * Math.PI / 180 && this.hycSide && Math.sign(d) !== this.hycSide) d = d + 2 * Math.PI * this.hycSide;
      else if (j === 16 && Math.abs(d) <= 150 * Math.PI / 180) this.hycSide = Math.sign(d) || this.hycSide;
      // (soft: beyond the cap 30 % of the excess still passes, so a turn reads as a turn; a hard clamp pinned coco's face at 30 deg)
      let ex = Math.abs(d) > cap ? (Math.abs(d) - cap) * Math.sign(d) * (1 - HYC_SOFT) : 0;
      // (sitpause: the face may change at most HYC_RATE per step from where it was; a clip switch in the pause snapped it 45 deg in a tick)
      if (j === 16 && this.pausePlant) {
        const dF = d - ex * w; let lim = dF;
        if (this.hycLast != null) { let dd = dF - this.hycLast; dd = Math.atan2(Math.sin(dd), Math.cos(dd)); if (Math.abs(dd) > HYC_RATE) lim = this.hycLast + Math.sign(dd) * HYC_RATE; }
        ex += (dF - lim) / Math.max(w, 1e-3); this.hycLast = lim; this.hycWalkLast = null;   // (hycrate: a walk resuming straight from the pause starts from the head)
      } else if (j === 16 && this.legOpt.has("hycrate")) {   // walking: limit against hycrate's own state; hycLast still records the face yaw shown, as before
        const dF = d - ex * w; let lim = dF;
        if (this.hycWalkLast != null) { let dd = dF - this.hycWalkLast; dd = Math.atan2(Math.sin(dd), Math.cos(dd)); if (Math.abs(dd) > HYCW_RATE) lim = this.hycWalkLast + Math.sign(dd) * HYCW_RATE; }
        ex += (dF - lim) / Math.max(w, 1e-3); this.hycWalkLast = w <= 1e-3 && lim === dF ? null : lim; this.hycLast = lim;   // (release: caught up -> forget)
      } else if (j === 16) this.hycLast = d - ex * w;
      if (Math.abs(ex) < 1e-4) { if (j === 15) continue; return; }
      // (j 15 takes 60 % of the excess, then j 16 the rest measured afresh)
      const turn = -ex * (j === 15 ? share : 1) * w;
      local[j] = qmul(qinv(gr[this.parents[j]]), qmul(qexp([0, turn, 0]), gr[j]));
    }
  }

  headCarriage(local, root, gain = 1) {
    // actions that pose the head themselves (sniff, head_bunt) fade the carriage out
    const own = this.action && this.actions[this.action]?.owns_head ? smoothstep(this.actW) : 0;
    const sw = this.stateW.map((x) => x * (1 - own) * gain), ws = 0.8 + 0.15 * (this.gait.params.gallop ?? 0);  // hold the gaze harder at gallop
    // (nosedown: the standing head carriage below held the head 8.5 cm above the chest and undid the sniff's nose-down: faded out
    // while the sniff action is in)
    const noseOff = this.legOpt.has("nosedown") && this.action === "sniff" ? smoothstep(this.actW) : 0;
    const w = (ws * sw[0] + 0.9 * sw[1] + 0.9 * sw[2]) * (1 - noseOff);
    if (w < 1e-3) return;
    const d2r = Math.PI / 180, speed = this.locoU ?? Math.hypot(this.sim.vel[0], this.sim.vel[2]);
    const mv = clamp(speed / 0.4, 0, 1), fast = clamp((speed - 0.8) / 0.6, 0, 1);
    // 1) neck: head height above the chest joint (stand alert 8.5 cm, walk 7, trot/dash 6), via the neck joint
    // gated smoothly on the standing weight (a hard sw[0] > 0.3 switch popped the neck ~10x the mocap's p99 when a
    // sit / loaf began or a stand-up handed back to MM)
    const ng = sw[0] * smoothstep(clamp((sw[0] - 0.1) / 0.4, 0, 1));
    if (ng > 1e-3) {
      const dyT = 0.085 * (1 - mv) + (0.07 * (1 - fast) + 0.06 * fast) * mv;
      for (let it = 0; it < 4; it++) {
        const { gp, gr } = fk(local, root, this.off, this.parents);
        const nk = sub(gp[16], gp[15]), L = len(nk), hz = Math.hypot(nk[0], nk[2]);
        const err = (dyT - (gp[16][1] - gp[6][1])) * ng;
        const dth = clamp(err / Math.max(hz, 0.4 * L), -0.35, 0.35);           // raise (+) / lower (-)
        const axis = unit(cross([0, 1, 0], unit([nk[0], 0, nk[2]])));          // to the cat's left
        local[15] = qmul(qinv(gr[this.parents[15]]), qmul(qexp(scl(axis, -dth)), gr[15]));
      }
    }
    // 2) face: nose a little below the rest orientation when moving (walk ~15 deg), near level standing
    const noseDown = sw[0] * (5 * (1 - mv) + 15 * mv);
    const tgt = this.restHeadPitch + d2r * (sw[1] * 4 + sw[2] * 9 - noseDown);
    for (const [j, share] of [[16, 1.0], [16, 1.0]]) {
      const { gp, gr } = fk(local, root, this.off, this.parents);
      const v = sub(gp[32], gp[16]), cur = Math.atan2(v[1], Math.hypot(v[0], v[2]));
      const err = (tgt - cur) * w * share, axis = unit(cross([0, 1, 0], unit(v)));
      local[j] = qmul(qinv(gr[this.parents[j]]), qmul(qexp(scl(axis, -err)), gr[j]));
    }
  }

  breathe(local) {
    if (!this.breatheOn) return;
    const speed = this.locoU ?? len(this.sim.vel), rate = 0.45 + 1.2 * Math.min(speed, 1.5);
    const amp = (1.2 * Math.PI / 180) * (1 + 0.5 * this.stateW[2]), ph = Math.sin(2 * Math.PI * rate * this.t);
    for (const j of [3, 4, 5]) local[j] = qmul(qexp([amp * ph / 3, 0, 0]), local[j]);
    local[6] = qmul(qexp([-amp * ph, 0, 0]), local[6]);
  }

  tailLayer(local, dt, root = null) {
    // posture weights for the tail: as the rump comes up off the floor (canonical pelvis 0.11 -> 0.16 m) the sit / lie
    // carriage (incl. the sideways wrap) hands over to the standing one, even while the action still weights sit/lie
    // (a wrapped tail swung up over the back when the rear rose first out of a loaf)
    // ... the CARRIAGE hand-over is slewed in time (raise over >= 1 s, lower over 0.5 s): keyed to the pelvis alone it finished
    // in ~0.2 s of a stand-up and the tail popped from flat to up (damian pass 9, r2). The floor-hug release and the droop
    // cap follow the real rump height (pinned to the floor with the rump up, the tail hung plumb).
    const rumpRaw = root ? smoothstep(clamp((root[1] - 0.11) / 0.05, 0, 1)) : 0;
    this.rumpUpS = (this.rumpUpS ?? rumpRaw) + clamp(rumpRaw - (this.rumpUpS ?? rumpRaw), -dt / 0.5, dt / 1.3);
    const rumpUp0 = smoothstep(this.rumpUpS), sl = (this.stateW[1] + this.stateW[2]) * rumpUp0;
    const sw = [this.stateW[0] + sl, this.stateW[1] * (1 - rumpUp0), this.stateW[2] * (1 - rumpUp0)], speed = this.locoU ?? len(this.sim.vel), n = 7, d2r = Math.PI / 180;
    // weight of the stand / locomotion tail carriage (retarget.tail_posture_blend): rump up (slewed: sit / lie drop it), not
    // stalking, and not in a stationary toy-play crouch (play_watch keeps the pelvis at ~0.15 m, so rump-up alone stayed ~0.8;
    // tim's D2 probe); toy chases at speed keep it. 0 = the old carriage with the sit wrap
    const playCrouch = (this.huntW ?? 0) * (1 - clamp(speed / 0.3, 0, 1));
    this.tailStandW = rumpUp0 * (1 - Math.max(this.stalkW ?? 0, playCrouch));
    this.tailCrouchW = rumpUp0 * Math.max(this.stalkW ?? 0, playCrouch);   // (retarget.tail_crouch_align)
    // retarget.tail_crouch_still (tim 2026-12-19, jason / sadie QA #148 "held bolt upright like a bottle brush" in the still play crouch): the crouch
    // alignment weight only for a near-STILL crouch (fades out 0.03 -> 0.10 m/s), so play walks keep today's carriage; opt-in, with tail_crouch_align
    // eased over 0.5 s (an instant speed gate flipped the carriage between crouches and short moves: tail-tip jumps > 5 cm 124 -> 183)
    if (this.tailCrouchStill) { const sg = 1 - smoothstep(clamp((speed - 0.03) / 0.07, 0, 1)); this.tcStillS = (this.tcStillS ?? sg) + (sg - (this.tcStillS ?? sg)) * (1 - Math.exp(-dt / 0.5)); this.tailCrouchW *= this.tcStillS;
      // (tim 2026-12-19, jack's v25 hardening / jason: flip scope = blind scope) tailCrouchW follows huntW / stalkW, so it also lowered the tail in
      // PLAY stand (-100 deg), slow play walks, pounce_wiggle and HIDE's crouch_watch, and in jumps the stand-carriage chord alignment it switches on
      // swung the tail UP (+55..85). Gated to the blinded postures: brain action PLAY with the controller tag crouch_watch / bat, eased over 0.25 s
      // (v4: the gate follows the action's own blend weight actW and is 0 at / below 0.5, where the reported tag leaves the crouch, so the low tail doesn't leak into the stand
      // the crouch blends out to; a 0.1 s ease only for the PLAY flag flipping)
      const tg = this.tcPlay && (this.action === "crouch_watch" || this.action === "bat" || (this.tailCrouchWiggle && this.action === "pounce_wiggle")) ? smoothstep(clamp((this.actW - 0.5) / 0.3, 0, 1)) : 0;
      this.tcTagS = (this.tcTagS ?? tg) + (tg - (this.tcTagS ?? tg)) * (1 - Math.exp(-dt / 0.1)); this.tailCrouchW *= this.tcTagS; }
    // per-joint pitch, accumulated down the chain (deg). Relaxed carriage = low soft S (dip near the base,
    // tip lifted); "up_hook" (tail_up input, greeting/feeding) = raised with a forward-hooked tip.
    const walk = [5, -12, -6, 2, 10, 14, 12], trot = [8, -6, -4, 0, 4, 6, 6], stand = [-15, -8, -4, 2, 8, 12, 10];
    const upHook = [55, 25, 10, 0, -5, 15, 35], tu = clamp(this.tailUp ?? 0, 0, 1);
    const sit = [-45, -15, -5, 0, 0, 0, 0], lie = [-50, -10, 0, 0, 0, 0, 0];
    // sit/lie wrap: turn sideways right at the base so the tail hugs the flank toward the forepaws (a curl that built
    // up only toward the tip left a stub sticking out behind the rump; tim). Side: input.tail_side (+1 left, -1 right)
    const curlD = [40, 35, 30, 25, 20, 15, 10], side = this.tailSide ?? -1;
    const sp = clamp(speed / 0.5, 0, 1), tr = clamp((speed - 0.6) / 0.6, 0, 1);
    // standing carriage referenced to the HORIZONTAL, not the pelvis: the base segment aims ~35 deg below horizontal at a
    // stand (25 walking, 15 trotting) whatever the pelvis tilt (the dog mocap's standing pelvis is steep: the
    // pelvis-relative profile hung the tail ~70 deg down, near plumb; damian: "reads as broken")
    const back = qrot(local[0], [0, 0, -1]), p0 = Math.atan2(-back[1], Math.hypot(back[0], back[2])) / d2r;   // deg below horiz.
    // hunting (toy play, stalk) keeps the low carriage; relaxed stand / walk / trot carry the tail level to raised
    // (damian, once retarget.tail_base_align made every cat show this carriage: -35 deg read "dejected" outside play).
    // (deg below horizontal; negative = above). The weight slews over ~0.5 s so a play bout doesn't flip the tail.
    this.huntW = (this.huntW ?? 0) + ((this.toy ? 1 : 0) - (this.huntW ?? 0)) * (1 - Math.exp(-dt / 0.5));
    const hunt0 = (1 - tr) * (35 * (1 - sp) + 25 * sp) + tr * 15, relax0 = (1 - tr) * (-10 * (1 - sp) - 25 * sp) - tr * 15 + (1 - tr) * this.tailRelaxOff * (this.tailPostureBlend ? this.tailStandW : 1);
    const want0 = relax0 + (hunt0 - relax0) * this.huntW;
    const goal = new Float64Array(14);
    for (let i = 0; i < n; i++) {
      const k = i / (n - 1);
      let up = i === 0 ? p0 - want0 : (1 - tr) * (stand[i] * (1 - sp) + walk[i] * sp) + tr * trot[i];
      up = up * (1 - tu) + upHook[i] * tu;
      goal[i * 2] = (sw[0] * up + sw[1] * sit[i] + sw[2] * lie[i]) * d2r;
      // never plumb while (partly) standing, e.g. during a stand-up with the sit wrap still weighted: base <= 60 deg down
      if (i === 0) {   // (gate: some standing weight, or the rump already up off the floor, e.g. mid stand-up)
        const rumpUp = rumpRaw;
        const gate = Math.max(smoothstep(clamp((sw[0] - 0.15) / 0.4, 0, 1)), rumpUp * (1 - this.interW));
        goal[0] = Math.max(goal[0], goal[0] * (1 - gate) + (p0 - 60) * d2r * gate);
      }
      if (this.interW > 0) {               // held: hang in line with the (vertical) spine; air: back for balance
        const g = this.inter === "held" ? 0 : 10 * d2r;
        goal[i * 2] = goal[i * 2] * (1 - this.interW) + g * this.interW;
      }
      const ex = this.tailExpressive ? 1 : 0;
      const curl = side * -1 * curlD[i] * d2r * (sw[1] + sw[2]);   // posture, not expression: independent of tailExpressive
      const sway = ex * 6 * d2r * Math.sin(2 * Math.PI * 0.35 * this.t - 2 * k) * (0.3 + k) * (1 - 0.7 * sp);
      const flick = ex * 10 * d2r * k ** 3 * Math.sin(2 * Math.PI * 1.7 * this.t) * Math.max(0, Math.sin(2 * Math.PI * 0.11 * this.t)) ** 8;
      const hunt = this.action === "crouch_watch" || this.action === "pounce_wiggle" ? smoothstep(this.actW) : 0;   // hunting: tip twitch
      const twitch = hunt * ((this.strike || this.legOpt.has("wiggle")) && this.action === "pounce_wiggle" ? 34 : 22) * d2r * k ** 2 * Math.sin(2 * Math.PI * 2.2 * this.t + 1.3 * Math.sin(2 * Math.PI * 0.4 * this.t));
      const lag = -clamp(this.sim.angvel, -3, 3) * 0.12 * (0.5 + k);
      // gait-coupled sway (ours, not expressive): slow lateral swing with the stride, larger toward the tip
      const gph = this.gait?.params?.phase ?? 0, gw = sp * sw[0] * (1 - tu * 0.7);
      const gsway = gw * 5 * d2r * Math.sin(2 * Math.PI * gph - 2.2 * k) * (0.25 + k);
      goal[i * 2 + 1] = curl + sway + flick + lag + gsway + twitch;
    }
    for (let i = 0; i < 14; i++) {      // spring toward goal, tip lags more
      // carriage (pitch, even i) swings slowly: ~0.6-0.8 s for a full up/down change (damian: the r2 tail snapped
      // horizontal -> vertical in < 0.25 s); the sideways channel (wrap, gait sway, flicks) stays quick
      const hl = (i % 2 === 0 ? 0.22 : 0.12) + 0.2 * (Math.floor(i / 2) / (n - 1));          // softer chain, tip lags more
      const x = [this.tailAng[i] - goal[i]], v = [this.tailVel[i]];
      decaySpring(x, v, hl, dt); this.tailAng[i] = x[0] + goal[i]; this.tailVel[i] = v[0];
    }
    let gPrev = local[0], C = [0, 0, 0, 1];
    for (let i = 0; i < n; i++) {
      const j = this.tail[i];
      C = qmul(C, qmul(qexp([0, this.tailAng[i * 2 + 1], 0]), qexp([this.tailAng[i * 2], 0, 0])));
      if (i === n - 1) { local[j] = [0, 0, 0, 1]; break; }
      const want = qrot(local[0], qrot(C, [0, 0, -1]));
      const gj = qmul(swing(qrot(gPrev, this.off[this.tail[i + 1]]), want), gPrev);
      local[j] = qmul(qinv(gPrev), gj); gPrev = gj;
    }
  }

  tailFloor(local, gp, gr, root, floor = 0.012) {
    for (const j of this.tail.slice(1)) {
      const p = this.parents[j];
      if (gp[j][1] >= floor) continue;
      const d = sub(gp[j], gp[p]), L = len(d), h = Math.hypot(d[0], d[2]) + 1e-9;
      const ny = clamp(floor - gp[p][1], -L * 0.98, L * 0.98), nh = Math.sqrt(Math.max(L * L - ny * ny, 1e-9));
      const gq = qmul(swing(d, [d[0] / h * nh, ny, d[2] / h * nh]), gr[p]);
      local[p] = qmul(qinv(gr[this.parents[p]]), gq);
      ({ gp, gr } = fk(local, root, this.off, this.parents));
    }
    return { gp, gr };
  }

  footIk(local, gp, gr, root, dt, wg) {
    const A = this.db.A, i = this.i;
    const con = [0, 1, 2, 3].map((k) => !!A.contacts[i * 4 + k]);
    let gt = null;
    const pivot = [this.charPos[0], 0, this.charPos[2]], vel = [this.sim.vel[0], 0, this.sim.vel[2]];
    // the gait starts from where the paws really are (their locks, else last frame's paws), not the DB pose's paw spots:
    // stance paws are pinned to these prints, and seeding them from the DB pose snapped a planted paw up to 12 cm
    const now = this.paws.map((p, k) => { const q = this.locks[k] ?? this.lastPaws?.[k];   // (> 25 cm off: relocated / landed)
      return q && Math.hypot(q[0] - gp[p][0], q[2] - gp[p][2]) < 0.25 ? q : null; });
    // (walkoffstart also on walkOff: tim woe2, turn_first is never set in the browser, so the 11-23 browser A/B of walkoffstart never ran it)
    this.gait.creep = !!this.stalk && this.legOpt.has("creep"); this.gait.midStart = this.legOpt.has("walkoffstart") && !!(this.turnFirst || this.walkOff) && !this.stalk; this.gait.reachR = this.legOpt.has("reach") && !this.stalk ? +(this.reachR ?? 0.8) : 1; this.gait.reachFR = this.legOpt.has("freach") && !this.stalk && this.loco !== false ? +(this.reachFR ?? 0.8) : 1;   // LOCOMOTE only (jason: play skating strictly no worse)   // (not the stalk creep: there it cost skating +0.5-1 pt)
    // ?legs=woshort (kim 2026-11-23, tim woe4: woahead did not cut the walk-off hind trail, 18 -> 19.5 cm, and slipped planted paws):
    // on a walk-off the hind stance is shortened further (duty x WOSHORT on top of reach), so the first hind lifts before the
    // accelerating hip leaves its print far behind
    if (this.legOpt.has("woshort") && this.walkOff && !this.stalk) this.gait.reachR *= WOSHORT;
    this.gait.leadU = this.legOpt.has("woahead") && this.walkOff ? this.reqSpeed ?? 0 : 0;
    this.gait.catStride = this.legOpt.has("catstride") && !this.stalk;
    this.gait.highSwing = this.legOpt.has("highswing") && !this.stalk;
    if (wg > 0) gt = this.gait.step(dt, vel, gp, pivot, this.sim.angvel, now); else this.gait.active = false;
    this.stance = con.slice();
    // steady, speed-derived crouch (+ nose-down pitch for the shorter forelimb)
    let needH = 0, needF = 0;
    if (wg > 0) {
      // reach crouch, capped (damian P2-3: the old 0.9 x front-leg budget + full half-stance dropped the shoulders
      // 5-9 cm = ferret walk). The paw roll takes 15% of the half-stance; crouch capped at CROUCH_CAP (stalk = PLAY)
      const u = Math.hypot(vel[0], vel[2]), { F, D, Dh, Df } = this.gait.params, hz = 0.85 * u * ((Dh ?? D) / F) / 2 + 0.005, hzF = 0.85 * u * ((Df ?? D) / F) / 2 + 0.005;   // hz: hind half-stance, hzF: fore
      const hipH = 0.5 * (gp[17][1] + gp[21][1]), shH = 0.5 * (gp[7][1] + gp[11][1]);
      // leg budget: 95% of the leg on relaxed walks (tall), 90% by 0.7 m/s (brisk walks sit a little lower; the
      // dog-mocap walk already carries the shoulders ~5 cm below the hips, and the rig has no scapula glide)
      // ?legs=tallwalk (kim 2026-11-23, sadie #21 "low-rider", jack: live r2 trots with the pelvis at 0.88 of rest standing height vs
      // ~0.96 in its real walks): the budget stays at 0.97 at any walk speed and the hip crouch is capped at TALL_CAP, so a brisk
      // walk shortens its reach instead of sitting lower
      const tall = this.legOpt.has("tallwalk") && !this.stalk;
      const lb = tall ? 0.97 : 0.95 - 0.05 * clamp((u - 0.4) / 0.3, 0, 1);
      const Lh = lb * 0.5 * (this.legLen[2] + this.legLen[3]), Lf = lb * 0.5 * (this.legLen[0] + this.legLen[1]);
      needH = Math.min(tall ? TALL_CAP : CROUCH_CAP, Math.max(0, hipH - Math.sqrt(Math.max(Lh * Lh - hz * hz, 1e-6)))) * wg;
      needF = Math.min(needH + CROUCH_CAP, Math.max(0, shH - Math.sqrt(Math.max(Lf * Lf - hzF * hzF, 1e-6)))) * wg;
      this.stalkW = (this.stalkW ?? 0) + ((this.stalk ? 1 : 0) - (this.stalkW ?? 0)) * (1 - Math.exp(-dt / 0.3));
      // stalk (PLAY only): belly low, head forward. 7.5 cm (was 4.5: the creep stood at ~0.195 m vs crouch_watch 0.152; tim's
      // probe / damian "belly-low creep")
      // (front 7.5 cm too, not 9: with the extra pitch the shoulders sat at ~7 cm and the planted forelegs folded to ~30% of
      // their length; the r2 cage squashes them and the cat seems to float; jack / tim, miss strip)
      needH += 0.075 * this.stalkW * wg; needF += 0.075 * this.stalkW * wg;
      needF = needH + (needF - needH) * (1 - (this.gait.params.gallop ?? 0));   // no front dip at gallop
    }
    // creep -> crouch (watch / wiggle / bat; kim 2026-11-20, tim's proxy t 149.8 "tumble" at the bat start): once the tag leaves
    // "stalk" the gait weight uses the walk threshold (0 below 0.08 m/s), so while the creep slowed to the action's < 0.05 m/s
    // start the 7.5 cm stalk lowering sprang out and the body rose to MM's standing height (+4 cm in 0.25 s) before dropping
    // into the crouch. Keep the lowering on from the creep until the requested crouch action starts (its pre / enter hold
    // the drop, above); 2 s at most
    {
      const crouchReq = !!this.toy && ["crouch_watch", "pounce_wiggle", "bat"].includes(this.actReq);
      if (this.stalk && Math.hypot(vel[0], vel[2]) > 0.09) this.creepPend = 0;
      else if (this.creepPend != null) { this.creepPend += dt; if (!crouchReq || this.action || this.creepPend > 2) this.creepPend = null; }
      if (this.creepPend != null && crouchReq && this.legOpt.has("norise")) { needH = Math.max(needH, 0.075); needF = Math.max(needF, needH); }
    }
    let x = [this.drop - needH], v = [this.dropV]; decaySpring(x, v, 0.25, dt); this.drop = x[0] + needH; this.dropV = v[0];
    const pt = Math.max(needF - needH, 0); x = [this.pitchDrop - pt]; v = [this.pitchDropV]; decaySpring(x, v, 0.25, dt);
    this.pitchDrop = x[0] + pt; this.pitchDropV = v[0];
    const dd = Math.max(this.drop, 0), fd = Math.max(this.pitchDrop, 0);
    const fwd = qrot(qyaw(this.charYaw), [0, 0, 1]);
    if (dd > 0 || fd > 0) {
      const span = len(sub(scl(add(gp[7], gp[11]), 0.5), scl(add(gp[17], gp[21]), 0.5))) + 1e-6;
      const axis = unit(cross([0, 1, 0], fwd));
      local[0] = qmul(qexp(scl(axis, Math.asin(Math.min(fd / span, 0.5)))), local[0]);
      root = [root[0], root[1] - dd, root[2]];
      ({ gp, gr } = fk(local, root, this.off, this.parents));
    }
    for (let k = 0; k < 4; k++) {
      const paw = this.paws[k];
      this.relock = this.relock ?? [null, null, null, null];
      if (con[k]) { if (!this.locks[k]) { this.locks[k] = [gp[paw][0], 0, gp[paw][2]]; this.relock[k] = null; } this.lockW[k] = 1; }
      else { this.lockW[k] = Math.max(0, this.lockW[k] - dt / (this.lockRel?.[k] ?? 0.08)); if (this.lockW[k] === 0) { this.locks[k] = null; this.relock[k] = null; if (this.lockRel) this.lockRel[k] = 0.08; } }   // (a stale re-step resumed
      // on a later lock and dragged the paw to an old spot)
      let target = gp[paw].slice();
      // a held lock must be where the paw actually was last frame; > 5 cm off means something else (an interaction / jump
      // / action blend) drove the legs meanwhile: re-anchor it there (a stale lock 80 cm away re-stepped the paw across)
      const lp = this.lastPaws?.[k];
      if (this.locks[k] && this.lockW[k] >= 1 && !this.relock[k] && lp && Math.hypot(this.locks[k][0] - lp[0], this.locks[k][2] - lp[2]) > 0.05) {
        this.locks[k] = [lp[0], 0, lp[2]];
      }
      if (this.locks[k]) {
        // over-stretched lock (e.g. turning in place): take a quick step to the animated spot instead of snapping
        if (this.relock[k] && this.relock[k].f !== this.frame - 1) this.relock[k] = null;   // not advanced last step (an
        // interaction / jump owned the legs meanwhile): stale, its 'from' may be metres away
        // ?legs=worelock (kim 2026-11-23, woe5 split: in the walk-off fade-in (gait weight <= 0.5) the trailing hind paw is a DB-contact
        // lock held up to 12 cm behind the clip's paw): on a walk-off the hind locks re-step from WORELOCK instead
        const relockAt = this.legOpt.has("worelock") && this.walkOff && k >= 2 ? WORELOCK : 0.12;
        if (!this.relock[k] && Math.hypot(this.locks[k][0] - gp[paw][0], this.locks[k][2] - gp[paw][2]) > relockAt)
          this.relock[k] = { from: this.locks[k].slice(), t: 0 };
        if (this.relock[k]) this.relock[k].f = this.frame;
        if (this.relock[k]) {
          const R = this.relock[k]; R.t += dt; const u = smoothstep(clamp(R.t / 0.15, 0, 1)), to = [gp[paw][0], 0, gp[paw][2]];
          this.locks[k] = add(scl(R.from, 1 - u), scl(to, u)); this.locks[k][1] = (this.pausePlant ? 0.02 : 0.03) * Math.sin(Math.PI * u);
          if (R.t >= 0.15) { this.locks[k] = to; this.relock[k] = null; }
        }
        target = add(scl(gp[paw], 1 - this.lockW[k]), scl(this.locks[k], this.lockW[k]));
      }
      // (realsit: in the real-sit hold every low paw is planted too; the lifted clips' paws slide while labelled in contact, 4-8 %)
      const rsPlant = (this.rsW ?? 0) > 0;
      if (((this.stateW[1] + this.stateW[2] > 0.5 && !con[k]) || this.pausePlant || rsPlant) && gp[paw][1] < (this.pausePlant || rsPlant ? 0.1 : 0.08)) {   // plant hovering paws when sitting/lying (or sitpause's pause)
        if (!this.locks[k]) this.locks[k] = this.pausePlant && lp ? [lp[0], 0, lp[2]] : [gp[paw][0], 0, gp[paw][2]];
        this.lockW[k] = 1; target = this.locks[k].slice();
      }
      const ph = A.swing_phase[i * 4 + k];
      if (ph >= 0) target[1] += 0.025 * Math.sqrt(Math.max(0, Math.sin(Math.PI * ph)));
      if (gt) {
        if (gt.stance[k] && wg < 1) {      // blending out (stopping): keep the planted footprint
          this.locks[k] = this.gait.prints[k].slice(); this.lockW[k] = 1; target = this.gait.prints[k].slice();
        } else if (!(this.lockHold && this.locks[k] && this.lockW[k] >= 1 && !this.relock[k] && wg <= 0.5)) target = add(scl(target, 1 - wg), scl(gt.targets[k], wg));
        // (lockHold: while the DB still owns stance (wg <= 0.5) a fully locked paw keeps its lock instead of drifting with the
        // gait blend: 36-41% of sliding contact frames were locked paws mixed toward the gait's swing targets as wg ramped)
        if (wg > 0.5) { this.stance[k] = gt.stance[k]; if (gt.stance[k] && wg >= 1) { this.locks[k] = null; this.lockW[k] = 0; } }
      }
      // (sitpause v2: the pause's plant also wins over the gait still fading out after the stop: its swing targets lifted a forepaw 4.9 cm)
      if (this.pausePlant && this.locks[k] && gp[paw][1] < 0.1) { target = this.locks[k].slice(); target[1] = 0; this.stance[k] = true; }
      target[1] = Math.max(target[1], 0);
      if (this.lockHold && this.relockSwing && this.relock[k]) this.stance[k] = false;   // a relock is a quick STEP (3 cm lift), not a planted paw
      if (len(sub(target, gp[paw])) < 1e-5) continue;
      legSolve(local, gp, gr, this.off, this.parents, this.legs[paw], target, fwd, SIDE[k]);
      ({ gp, gr } = fk(local, root, this.off, this.parents));
    }
    return { gp, gr, root };
  }
}

// ------------------------------------------------------------------ retarget canonical -> viewer skeleton
function kabsch(A, B) {      // rotation R with R*a ~ b (Horn's quaternion method, small K)
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < A.length; k++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += A[k][r] * B[k][c];
  const [[Sxx, Sxy, Sxz], [Syx, Syy, Syz], [Szx, Szy, Szz]] = S;
  const N = [[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
    [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]];
  let v = [1, 0, 0, 0];   // power iteration on N + cI for the largest eigenvector
  const c = 4 * Math.max(1e-9, ...N.flat().map(Math.abs));
  for (let it = 0; it < 60; it++) {
    const w = [0, 1, 2, 3].map((r) => N[r].reduce((s, x, k) => s + x * v[k], 0) + c * v[r]);
    const n = Math.hypot(...w) || 1; v = w.map((x) => x / n);
  }
  return qnorm([v[1], v[2], v[3], v[0]]);
}

const SPRING = { fast: [0.15, 0.12], mid: [0.2, 0.18], slow: [0.3, 0.25] };
export function createController(skeleton, opts = {}) {
  const names = skeleton.map((j) => j.name);
  const tParents = skeleton.map((j) => j.parent ?? -1);
  const tOff = skeleton.map((j) => j.position.slice());
  // retarget.sleep_tail_wrap = R (m) / opts.sleepTailWrap (tim 2026-12-19, jason: loaf-sleep candidate A2, off-live; default 0 = unchanged): in the
  // sleep curl the tail follows the body's flank instead of aiming at the head (meant for a rolled body; on an upright loaf-sleep it fanned out
  // behind): each segment heads along the tangent of the pelvis -> chest capsule, round the rump to one side (latched per curl) and forward,
  // pushed back out when it comes within R of the axis. The floor hug / low-pass after it are as before.
  const sleepTailWrap = +(opts.sleepTailWrap ?? opts.retarget?.sleep_tail_wrap ?? 0) || 0;
  // retarget.sleep_as_curl / opts.sleepAsCurl (tim 2026-12-19, jason / jack: v20's db_override replaced only the curl pose, so the brain's sleep_side
  // (~48 % of sleep ticks, seed 99 93 %) still played the old side_lie "heap"): the brain's side-sleep tags play the sleep_curl action (the QA #145
  // loaf-sleep with its tail wrap) for this cat. Default off = unchanged.
  const sleepAsCurl = !!(opts.sleepAsCurl ?? opts.retarget?.sleep_as_curl);
  const tRestW = []; skeleton.forEach((j, k) => { tRestW[k] = tParents[k] < 0 ? tOff[k].slice() : add(tRestW[tParents[k]], tOff[k]); });
  const out = new Float32Array(0);
  const CHAINS_T = [["fl_shoulder", "fl_elbow", "fl_wrist", "fl_paw"], ["fr_shoulder", "fr_elbow", "fr_wrist", "fr_paw"],
    ["bl_hip", "bl_knee", "bl_ankle", "bl_paw"], ["br_hip", "br_knee", "br_ankle", "br_paw"]].map((c) => c.map((n) => names.indexOf(n)));
  const ctl = { joints: [], ready: null, core: null, loading: true, error: null };
  let st = null;    // retarget state, built once the db is in
  let st_faceAlign = null;

  ctl.ready = loadDb(opts.db ?? DEFAULT_DB, opts.loader).then((db) => {
    const core = new Core(db, opts); ctl.core = core; if (ctl.wandWant !== undefined) { core.wandLegsWant = ctl.wandWant; core.applyWandLegs(); }
    const cIdx = new Map(db.hdr.joints.map((n, k) => [n, k]));
    const map = names.map((n) => (cIdx.has(n) ? cIdx.get(n) : -1));      // target joint -> canonical joint
    // target-only joints that continue the tail past the canonical tip (cat46 extras tail7..tail11): driven by
    // copying the tip's bend (the curl continues) and the floor hug; otherwise they stayed straight = a pole
    const tipT = names.indexOf(db.hdr.joints[db.hdr.tail[db.hdr.tail.length - 1]] ?? "tail6");
    const isDesc = (t, a) => { for (let u = tParents[t]; u >= 0; u = tParents[u]) if (u === a) return true; return false; };
    const extra = new Set(names.map((_, t) => t).filter((t) => map[t] < 0 && tipT >= 0 && isDesc(t, tipT)));
    const tailT = [...(db.hdr.tail ?? []).map((c) => names.indexOf(db.hdr.joints[c])).filter((t) => t >= 0), ...[...extra].sort((a, b) => a - b)];
    const joints = names.filter((n, t) => cIdx.has(n) || extra.has(t));
    ctl.joints = joints;
    const legT = (paw) => { const c = db.hdr.legs[paw].map((j) => names.indexOf(db.hdr.joints[j])); return c.every((x) => x >= 0) ? [0, 1, 2].reduce((s, i) => s + len(sub(tRestW[c[i + 1]], tRestW[c[i]])), 0) : 0; };
    const legC = (paw) => { const c = db.hdr.legs[paw]; return [0, 1, 2].reduce((s, i) => s + len(sub(db.rest[c[i + 1]], db.rest[c[i]])), 0); };
    const hind = [20, 24].map((p) => legT(p) / legC(p)).filter((x) => x > 0);
    // scale_mul (opt-in; kim 2026-11-23, jack's same-cage comparison vs r2's Lab4D-fitted walk frames: torso shape the same, but the real
    // cat carries its body ~2.2 cm (8 %) higher over straighter legs, lowest paw 29.7 vs 27.5 cm below the pelvis): multiplies s, i.e.
    // the canonical root height / stride on this skeleton; the leg IK then straightens the legs. ?scale_mul=, cat.json
    // retarget.scale_mul, or opts.scaleMul (tools). 1 = unchanged. At 1.08 (r2): pelvis +1.8-1.9 cm, root jerk +16..81 % (legs near full
    // reach), skating flat except coco wand +23 %
    const sMul = +(opts.scaleMul ?? (typeof location !== "undefined" ? new URLSearchParams(location.search).get("scale_mul") : null) ?? opts.retarget?.scale_mul ?? 1) || 1;
    const s = (opts.scale ?? (hind.length ? hind.reduce((a, b) => a + b) / hind.length : 1)) * sMul;
    // retarget options (cat.json "retarget", passed by the viewer): chain_align (bool), exclude_from_kabsch [names],
    // relative [names / globs like "tail*"]: those joints take the canonical clip's LOCAL rotations on top of their own
    // rest carriage, instead of being aligned to the canonical rest direction
    const rtO = opts.retarget ?? {}, rtX = new Set(rtO.exclude_from_kabsch ?? []);
    const glob = (g) => new RegExp("^" + g.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*") + "$");
    const rtRel = (rtO.relative ?? []).map(glob);
    const relT = new Set(names.map((n, t) => (rtRel.some((r) => r.test(n)) ? t : -1)).filter((t) => t >= 0));
    // per target joint: R_j with R_j * (target rest child dirs) ~ (canonical rest child dirs)
    const Rc = new Array(names.length).fill(null);      // alignments as computed (parents first: joint order is topological)
    const R = names.map((n, t) => {
      const c = map[t]; if (c < 0) return (Rc[t] = [0, 0, 0, 1]);
      let kids = names.map((_, u) => u).filter((u) => tParents[u] === t && map[u] >= 0 && len(tOff[u]) > 1e-6 && len(db.off[map[u]]) > 1e-6);
      // opts.retarget.exclude_from_kabsch: children left out of a multi-child alignment (a raised-tail rest's tail0
      // would otherwise drag the pelvis ~100 deg; tim, k421up)
      const kept = kids.filter((u) => !rtX.has(names[u]));
      if (kept.length) kids = kept;
      if (!kids.length) return null;
      // chain_align: a single-child joint first inherits its parent's alignment, then swings by the residual only
      // (independent minimal swings disagree between parent and child -> twist about the bone; k421up: 20-80 deg)
      if (kids.length === 1 && rtO.chain_align && tParents[t] >= 0 && Rc[tParents[t]]) {
        const Rp = Rc[tParents[t]];
        return (Rc[t] = qmul(swing(qrot(Rp, tOff[kids[0]]), db.off[map[kids[0]]]), Rp));
      }
      if (kids.length === 1) return (Rc[t] = swing(tOff[kids[0]], db.off[map[kids[0]]]));
      return (Rc[t] = kabsch(kids.map((u) => unit(tOff[u])), kids.map((u) => unit(db.off[map[u]]))));
    });
    for (let t = 0; t < names.length; t++) if (R[t] === null) R[t] = tParents[t] >= 0 ? R[tParents[t]] : [0, 0, 0, 1];
    // retarget.head_face_align (true = -22 deg, or a target pitch in deg; tim, coco): the head is aligned by its jaw/ear
    // children, which ignores where the FACE points in the rest. coco's low, flat rest head left its face ~45 deg more
    // nose-down than r2's in every pose. Pitch the head's alignment about the canonical lateral axis so the rest face
    // direction (head -> eye midpoint) sits at the canonical face pitch (r2_cage -25, tabby -19.5: -22). Opt-in per asset
    // (fitted eye joints can sit off the eyes: r2_cage_v4e's 2 cm low would read as a 19 deg error).
    if (rtO.head_face_align) {
      const hT = names.indexOf("head"), eL = names.indexOf("eye_l"), eR = names.indexOf("eye_r");
      if (hT >= 0 && eL >= 0 && eR >= 0 && R[hT]) {
        const want = (typeof rtO.head_face_align === "number" ? rtO.head_face_align : -22) * Math.PI / 180;
        const fT = unit(sub(scl(add(tRestW[eL], tRestW[eR]), 0.5), tRestW[hT])), fc = qrot(R[hT], fT);
        const cur = Math.atan2(fc[1], Math.hypot(fc[0], fc[2])), d = want - cur;
        const pit = (q_) => { const v = qrot(q_, fc); return Math.atan2(v[1], Math.hypot(v[0], v[2])); };
        const qa = qexp([d, 0, 0]), qb = qexp([-d, 0, 0]), q = Math.abs(pit(qa) - want) <= Math.abs(pit(qb) - want) ? qa : qb;
        R[hT] = qmul(q, R[hT]); Rc[hT] = R[hT];
        // (jack 2026-11-19) the head's mapped descendants (jaw, ears, eyes, lids) take the same pitch: each joint's world
        // rotation is canonical-global x its OWN alignment, so they kept the old one and the jaw-skinned muzzle hinged away
        // from the head by the difference (small at -22, large at coco's ~+38). Exact while the jaw is closed (canonical rest
        // locals are identity); positions already followed through the head
        // Opt-in (retarget.head_face_align_children): r2_cage_a0's own correction is +21.8 deg, so its shipped, blind-reviewed look
        // has the jaw / ears on the pre-pitch alignment; turning it on changes that asset and needs its own A/B
        if (rtO.head_face_align_children) for (let t = 0; t < names.length; t++) if (map[t] >= 0 && isDesc(t, hT)) { R[t] = qmul(q, R[t]); Rc[t] = R[t]; }
        st_faceAlign = { from: cur * 180 / Math.PI, to: want * 180 / Math.PI }; ctl.faceAlign = st_faceAlign;   // (debug)
      }
    }
    // (headyawcap) this cat's rest face direction in canonical terms, R_head x (head -> eye midpoint): the cap holds the face the cat
    // shows (coco's eyes sit far up and forward of its head joint: its face swings ~1.5 x the jaw's yaw)
    { const hT = names.indexOf("head"), eL = names.indexOf("eye_l"), eR = names.indexOf("eye_r");
      if (hT >= 0 && eL >= 0 && eR >= 0 && R[hT]) core.faceVec = qrot(R[hT], unit(sub(scl(add(tRestW[eL], tRestW[eR]), 0.5), tRestW[hT])));
      // (headbend fallback, kim) this cat's snout reach in canonical units: |head -> eye midpoint| + 3 cm
      if (hT >= 0 && eL >= 0 && eR >= 0) core.hcLen = (len(sub(scl(add(tRestW[eL], tRestW[eR]), 0.5), tRestW[hT])) + 0.03) / s;
      // (headbend, tim 2026-11-27) this cat's own chain pelvis -> head (retarget's G = canonical global x R; unmapped joints follow their
      // parent) and its snout tip (eye midpoint + 0.4 x (eye midpoint - head), face_inside's point), in canonical units. head + faceVec x
      // hcLen on the canonical head fell ~10 cm short of coco's real face: its spine and neck are longer than the MANN dog's
      if (hT >= 0 && eL >= 0 && eR >= 0) { const ch = []; for (let t = hT; t >= 0; t = tParents[t]) ch.unshift(t);
        const m = scl(add(tRestW[eL], tRestW[eR]), 0.5), sn = add(m, scl(sub(m, tRestW[hT]), 0.4));
        core.snChain = ch.map((t) => ({ c: map[t], R: R[t] ?? [0, 0, 0, 1], off: scl(tOff[t], 1 / s) })); core.snTip = scl(sub(sn, tRestW[hT]), 1 / s); } }
    // paw joint height above its sole: the LOWEST rest paw (clamped 0..3 cm), the same for all four. Taking each paw's
    // own rest height planted paws in the air on skeletons whose rest doesn't stand on all fours (Lab4D pikachu's rest
    // forepaws are 5.7 cm up: its forelegs are short for its shoulder height)
    const restPawY = ["fl_paw", "fr_paw", "bl_paw", "br_paw"].map((n) => (names.indexOf(n) >= 0 ? tRestW[names.indexOf(n)][1] : 0));
    const pad0 = clamp(Math.min(...restPawY), 0, 0.03), padY = restPawY.map(() => pad0);
    const pelT = tRestW[names.indexOf("pelvis")] ?? [0, 0, 0];
    const legLenT = db.hdr.paws.map((paw) => legT(paw));     // target-skeleton leg lengths (shoulder/hip -> paw)
    const hipT = names.indexOf("pelvis"), shT = names.indexOf("chest");
    // per limb: (target girdle - target pelvis) - s * (canonical girdle - canonical pelvis), at rest, x/z only
    const tPel = tRestW[names.indexOf("pelvis")] ?? [0, 0, 0];
    const girdleOff = db.hdr.paws.map((paw) => {
      const cg = db.hdr.legs[paw][0], tg = names.indexOf(db.hdr.joints[cg]);
      if (tg < 0) return [0, 0, 0];
      const d = sub(sub(tRestW[tg], tPel), scl(sub(db.rest[cg], db.rest[0]), s)); return [d[0], 0, d[2]];
    });
    // per limb: how far this skeleton's leg SEGMENT proportions are from the scaled canonical ones (max |ratio - 1|).
    // Folding a differently proportioned leg onto the canonical paw spot over-closes the joints (Lab4D k421up: wrist ->
    // paw 11.5 cm vs 2.5 -> elbow 2 deg in sphinx; thigh 0.78x / shank 1.19x -> knee 13 deg in the curl). In the lying
    // family such limbs keep the rotation-copied pose (which folds like the canonical one) and the IK only keeps the
    // paw off the floor (propW = blend weight; 0 for the tabby: its segments are within 3%)
    const propW = db.hdr.paws.map((paw) => {
      const c = db.hdr.legs[paw], tj = c.map((j) => names.indexOf(db.hdr.joints[j]));
      if (tj.some((x) => x < 0)) return 0;
      let mm = 0;
      for (let i = 0; i < 3; i++) mm = Math.max(mm, Math.abs(len(sub(tRestW[tj[i + 1]], tRestW[tj[i]])) / Math.max(len(sub(db.rest[c[i + 1]], db.rest[c[i]])) * s, 1e-6) - 1));
      return clamp((mm - 0.1) / 0.1, 0, 1);
    });
    const strFrom = Math.max(1, Math.round(rtO.tail_straighten_from ?? 1)), straightQ = {};   // tail_rest_straighten: rest bend per tail joint
    for (let i = strFrom; i < tailT.length - 1; i++) { const t = tailT[i], ch = tailT[i + 1]; if (tParents[ch] === t && len(tOff[ch]) > 1e-6 && len(tOff[t]) > 1e-6) straightQ[t] = swing(tOff[ch], tOff[t]); }
    st = { plBack: rtO.pounce_land_back != null ? +rtO.pounce_land_back : null, s, sq: Math.sqrt(s), map, R, padY, relT, straightQ, tailAlign: clamp(+(rtO.tail_base_align ?? 0), 0, 1), tailAlignFrom: Math.max(0, Math.round(rtO.tail_align_from ?? 4)), tailRootScale: clamp(+(rtO.tail_root_scale ?? 1), 0, 1), tailStraighten: clamp(+(rtO.tail_rest_straighten ?? 0), 0, 1), tailStraightenFrom: Math.max(1, Math.round(rtO.tail_straighten_from ?? 1)), tailExtraBend: clamp(+(rtO.tail_extra_bend ?? 1), 0, 1), foreReach: clamp(+(rtO.fore_reach ?? 0.97), 0.7, 0.99), foreDropRoot: rtO.fore_drop === 'root', rootDrop: Math.max(0, +(rtO.root_drop ?? 0)), walkLift: clamp(+(rtO.walk_lift ?? 0), 0, 0.05), sitPlant: clamp(+(rtO.sit_plant_fore ?? 0), 0, 1), tailCrouchAlign: clamp(+(rtO.tail_crouch_align ?? 0), 0, 1), holdEye: rtO.hold_eye ?? null, sitHind: rtO.sit_hind_lift ? { m: 0.03, ease: 0.5, ...(typeof rtO.sit_hind_lift === "object" ? rtO.sit_hind_lift : { m: +rtO.sit_hind_lift }) } : null, eyeT: ['eye_l', 'eye_r'].map((n) => names.indexOf(n)).filter((j) => j >= 0), neckT: names.indexOf('neck'), headT: names.indexOf('head'), sh0: (() => { const sl = names.indexOf('fl_shoulder'), sr = names.indexOf('fr_shoulder'); return sl >= 0 && sr >= 0 ? 0.5 * (tRestW[sl][1] + tRestW[sr][1]) - pad0 : 0.18; })(), origin: [pelT[0], 0, pelT[2]], acc: 0, prev: null, cur: null, arrived: false, extra, tailT, tipT,
           legLenT, hipT, shT, girdleOff, propW };
    { const ix_ = (n) => names.indexOf(n); st.gjF = [ix_("fl_shoulder"), ix_("fr_shoulder")]; st.gjH = [ix_("bl_hip"), ix_("br_hip")];   // (sitgap)
      st.shGap = st.gjF.every((j) => j >= 0) ? Math.abs(tRestW[st.gjF[0]][0] - tRestW[st.gjF[1]][0]) : 0; }
    // the reach the TARGET legs really have (the retarget re-solves them, capped at fore_reach x their own length), in canonical
    // units: the strike tap clamps to it (r2's forelegs are shorter than the canonical leg x s: the tap stopped 6 cm short)
    core.legReachC = legLenT.map((L_, k) => L_ * (k < 2 ? st.foreReach : 0.97) / st.s);
    st.cur = st.prev = retarget(core.step([0, 0, 0], 0, 0));
    ctl.loading = false;
    return ctl;
  }).catch((e) => { ctl.error = e; console.error("mm_controller:", e); throw e; });

  // the motion tag wins over the action name (tag "sphinx" + action "LOAF" -> sphinx; tim)
  const matchAction = (t) => {
    t = (t ?? "").toLowerCase();
    if (/\bbat\b|^bat|_bat|swat/.test(t)) return "bat";
    if (/wiggle/.test(t)) return "pounce_wiggle";
    // (crouch_gather, the brain's strike gather before a bat, lands here: a still crouch, the same pose as bat)
    if (/play_watch|crouch|hunt_watch/.test(t)) return "crouch_watch";
    // (kim 2026-11-23, sadie #20 / #22: the brain's EXPLORE hold tag explore_paw matched no action and played as a plain stand)
    if (/sniff|explore_paw/.test(t)) return "sniff";
    if (/bunt|cheek|rub/.test(t)) return "head_bunt";
    if (/groom|lick|wash/.test(t)) return "groom";
    if (/stretch/.test(t)) return "stretch";
    if (sleepAsCurl && /sleep_side|side_lie|sleep_flat/.test(t)) return "sleep_curl";   // (retarget.sleep_as_curl, see createController)
    if (/sleep_side|side_lie|sleep_flat/.test(t)) return "sleep_side";
    if (/sleep|curl|nap/.test(t)) return "sleep_curl";
    if (/sphinx/.test(t)) return "sphinx";
    if (/loaf/.test(t)) return "loaf";
    if (/lie|rest/.test(t)) return "sphinx";
    if (/sit/.test(t)) return "sit";
    return null;
  };
  // an explicit standing / locomotion tag wins over the action name: during a brain action's settle the tag is "stand" /
  // "sniff" while the action is already LOAF, and falling back to the action started the loaf and searched lying MM
  // frames, dropping the pelvis 0.19 -> 0.06 m and back within ~0.5 s at every tag switch (tim, v4 reel)
  const STAND_TAG = /^(stand|idle|walk|trot|run|gallop|dash|sniff|alert|look|explore|approach|follow)/;
  const tagToAction = (tag, action) => matchAction(tag) ?? (STAND_TAG.test((tag ?? "").toLowerCase()) ? null : matchAction(action));
  const tagToState = (tag, action) => {
    if (STAND_TAG.test((tag ?? "").toLowerCase())) return 0;
    const t = `${tag ?? ""} ${action ?? ""}`.toLowerCase();
    if (/lie|loaf|sleep/.test(t)) return 2;
    if (/sit|groom/.test(t)) return 1;
    return 0;
  };

  // ?legs=plock (kim 2026-11-23, jason: paw skating): an output-stage paw lock on the TARGET skeleton, after every other paw
  // target (gait, actions, sit plant, crouch holds, retarget offsets). footIk's canonical locks run only outside actions
  // (actW 0) and are then moved again by the retarget, so planted paws still slid. Stance is re-derived per step from the
  // target itself: on the floor (< 1.2 cm) and either DB stance or slow (< 15 cm/s). A planted paw is pinned to its
  // x / z (y follows the animation; blend in 0.1 s); it lets go at lift-off, or re-steps (0.2 s, 2 cm lift) when the animation has moved
  // > 6 cm away or the girdle can no longer reach it (max-reach guard). Strikes, interactions and jumps release at once.
  const PL_REL = +(opts.plRel ?? 0.2), PL_LIFT = +(opts.plLift ?? 0.02), PL_IN = +(opts.plIn ?? 0.1), PL_S = opts.plQuintic === false ? (x) => x : (x) => x * x * x * (x * (6 * x - 15) + 10);   // quintic blends; s, m, s (A/B knobs)
  // (sweep, 3 seeds x 2 cats, wand / viewer, on top of dgfreeze: release 0.1-0.15 s skates -36..-51% but paw jerk p95 +13..+27%;
  // 0.25-0.35 s without a lift slides on the floor while letting go; 0.2 s + 2 cm lift: -28..-39%, paw jerk p95 +3..+14%)
  function pawLock(k, tgt, girdle, core, allow = true) {
    const P = (st.pl ??= [0, 1, 2, 3].map(() => ({ lock: null, w: 0, rel: null, prev: null })))[k], h = DT * st.sq;
    const raw = tgt.slice(), v = P.prev ? Math.hypot(raw[0] - P.prev[0], raw[2] - P.prev[2]) / h : 0; P.prev = raw;
    const busy = (core.inter && core.inter !== "release") || core.jump || (core.batAim?.k === k && core.batAim.w > 0) || (core.batApex?.k === k && core.batApex.w > 0);
    const planted = allow && !busy && raw[1] - st.padY[k] < 0.012 && (core.stance[k] || v < 0.15);
    const reach = (k < 2 ? st.foreReach : 0.97) * st.legLenT[k];
    if (P.lock && (busy || Math.hypot(P.lock[0] - raw[0], P.lock[2] - raw[2]) > 0.25)) { P.lock = null; P.w = 0; P.rel = null; }   // relocated / handled
    if (P.rel) {   // letting go: from the frozen spot to the animated target (lifted when it is a re-step)
      P.rel.t += h; const u = PL_S(clamp(P.rel.t / PL_REL, 0, 1));
      const out = add(scl(P.rel.from, 1 - u), scl(raw, u)); out[1] = raw[1] + (P.rel.step ? PL_LIFT * Math.sin(Math.PI * u) : 0);   // (x / z only: y follows the animation)
      if (P.rel.t >= PL_REL) P.rel = null; else return out;
    }
    if (!planted) {   // lift-off: ease off the lock instead of snapping to the animated paw
      if (!P.lock || P.w <= 0) { P.lock = null; P.w = 0; return raw; }
      const from = add(scl(raw, 1 - PL_S(P.w)), scl(P.lock, PL_S(P.w))); P.rel = { from, t: 0, step: false }; P.lock = null; P.w = 0; return from;
    }
    if (!P.lock) { P.lock = [raw[0], raw[1], raw[2]]; P.w = 0; }
    P.lock[1] = raw[1];
    const far = Math.hypot(P.lock[0] - raw[0], P.lock[2] - raw[2]) > 0.06 * st.s || len(sub(P.lock, girdle)) > reach;
    const cur = add(scl(raw, 1 - PL_S(P.w)), scl(P.lock, PL_S(P.w)));
    if (far) { P.rel = { from: cur, t: 0, step: true }; P.lock = null; P.w = 0; return cur; }
    P.w = Math.min(1, P.w + h / PL_IN); const wq = PL_S(P.w);
    return add(scl(raw, 1 - wq), scl(P.lock, wq));
  }
  function retarget(res0) {
    // canonical globals -> target locals; root scaled; final paw IK on target proportions
    // opts.perchFix (kim 2026-12-24, jason; the light app's &interact=1 mind only): on a raised support the pass runs relative to the support, as on the
    // floor, and the root / paw targets are lifted back at the end. Its floor tests (sit forepaw plant, planted / swinging paws, rump low) read the
    // lifted canonical heights, so a perched sit kept its forepaws 2.6 cm up (light room B / room1, brain_loop supportY probe). Not in jump flight or a relocation
    const SH = opts.perchFix && !ctl.core.reloc && !(ctl.core.jump && ctl.core.inter === "jflight") ? ctl.core.supportY : 0, toyR = (t) => (SH && t ? [t[0], t[1] - SH, t[2]] : t);
    const res = SH ? { ...res0, root: [res0.root[0], res0.root[1] - SH, res0.root[2]], gp: res0.gp.map((p) => [p[0], p[1] - SH, p[2]]) } : res0;
    const core = ctl.core, { gp: cgp, local: cl } = res;
    const cg = fk(cl, res.root, core.off, core.parents).gr;
    const T = names.length, G = new Array(T), L = new Array(T);
    const tw0 = core.tailPostureBlend ? clamp(core.tailStandW ?? 1, 0, 1) : 1;          // stand-carriage weight
    // retarget.tail_crouch_align (0..1, opt-in; jason 2026-11-19 review: "the play crouch with the tail up reads as a stand"):
    // tail_posture_blend drops the stand weight to 0 in a still toy-play crouch / stalk, which also switched tail_base_align
    // off, so r2's tail took its own REST carriage (~70 deg up: a pillar) instead of the canonical hunting carriage (base
    // ~35 deg below horizontal, damian: on / just above the floor behind). Keeps the chord alignment on there.
    // ... and the rest of the stand treatment (root scale, extra bend): the chord alignment alone left r2's first 4 joints on
    // their raised rest (tail top 0.20 m over hips at 0.14)
    const tw = Math.min(1, tw0 + st.tailCrouchAlign * clamp(core.tailCrouchW ?? 0, 0, 1) * (1 - tw0));
    const rootSc = 1 - tw * (1 - st.tailRootScale), extraB = 1 - tw * (1 - st.tailExtraBend), alignW = st.tailAlign * tw, straW = st.tailStraighten * tw;
    for (let t = 0; t < T; t++) {
      const c = st.map[t];
      G[t] = c >= 0 ? qmul(cg[c], st.R[t]) : (tParents[t] >= 0 ? qmul(G[tParents[t]], [0, 0, 0, 1]) : [0, 0, 0, 1]);
      L[t] = tParents[t] < 0 ? G[t] : qmul(qinv(G[tParents[t]]), G[t]);
      if (c >= 0 && st.relT.has(t) && tParents[t] >= 0) {   // own rest carriage
        L[t] = cl[c].slice(); G[t] = qmul(G[tParents[t]], L[t]);
        // + a gentle droop along the chain (4 deg per joint past the base, about the body's lateral axis): a raised rest
        // carriage copied joint by joint read as a rigid stick (damian, r2)
        if (st.tailT.indexOf(t) >= 1) {
          const y = core.charYaw, lat = [Math.cos(y), 0, -Math.sin(y)];
          G[t] = qmul(qexp(scl(lat, TAIL_DROOP)), G[t]); L[t] = qmul(qinv(G[tParents[t]]), G[t]);
        }
      }
      // retarget.tail_root_scale (0..1, default 1; tim's v4e stub): the relative tail joints BEFORE tail_align_from take only
      // this share of the canonical local (slerp from the rest carriage): r2's rest tail already rises ~60-75 deg, and the
      // full canonical base lift on top folded it forward over the rump (tail-base tets x0.87 volume)
      if (c >= 0 && st.relT.has(t) && rootSc < 1) {
        const ti = st.tailT.indexOf(t);
        if (ti >= 0 && ti < st.tailAlignFrom) { L[t] = qslerp([0, 0, 0, 1], L[t], rootSc); G[t] = qmul(G[tParents[t]], L[t]); }
      }
      // extras (cat46 tail7..tail11 past the canonical tip) continue the tip's bend; retarget.tail_extra_bend (0..1, default
      // 1) scales it: 5 extra joints each copying the full tip bend compound into a tight curl
      if (st.extra?.has(t)) { L[t] = extraB < 1 ? qslerp([0, 0, 0, 1], L[tParents[t]], extraB) : L[tParents[t]].slice(); G[t] = qmul(G[tParents[t]], L[t]); }
      // retarget.tail_rest_straighten (0..1, stand weight; tim's "squirrel" walk tail): r2's REST tail zigzags steeply up
      // (segment pitch -16, 16, 69, 22, 74 .. deg), and tail_base_align re-aiming that chord bent the tip ~125 deg over the
      // back. Joints >= tail_straighten_from first undo this share of their rest bend (child segment swung onto the
      // incoming segment's direction), then take the canonical local: L = L_canon * slerp(I, R_straight, s)
      if (straW > 0 && st.straightQ?.[t]) { L[t] = qmul(L[t], qslerp([0, 0, 0, 1], st.straightQ[t], straW)); G[t] = qmul(G[tParents[t]], L[t]); }
    }
    let root = add(scl(res.root, st.s), st.origin);
    let { gp, gr } = fk(L, root, tOff, tParents);
    // relative tails (r2: its rest tail points ~70 deg UP): the canonical locals on top of that rest carriage made a vertical
    // "pillar" in every state (damian: greeting carriage while re-aiming at prey). retarget.tail_base_align (0..1) pitches
    // the tail base so its first segments follow the canonical tail's world pitch (the controller's carriage), keeping
    // the skeleton's own curve further down the chain.
    // relative tails, pitch only: the FULL chord (tail0 -> the skeleton's tip) is pitched to the canonical tail's full chord,
    // the rotation spread over joints tail_align_from .. tip (default 4: r2's first 4 tail joints sit within ~5 cm of the
    // root). tim's cage probe: any real rotation at the tail root folds r2's root tets flat into the rump (sigma_min ~0,
    // inverted F in every pose, the "rump spray"), raising or lowering alike. Two passes (a joint only moves the distal
    // part of the chord, so equal shares under-correct). Rotation about the body's lateral axis only (keeps each
    // segment's heading; a rebuilt heading bent near-vertical sub-chords at zero residual).
    if (alignW > 0 && st.tailT.length > st.tailAlignFrom + 1 && st.relT.has(st.tailT[0])) {
      const T = st.tailT, t0 = T[0], tE = T[T.length - 1], cT = (core.db.hdr.tail ?? []), c0 = st.map[t0], cE = cT.length ? cT[cT.length - 1] : -1;
      if (c0 >= 0 && cE >= 0) {
        const pitchOf = (d) => Math.atan2(d[1], Math.hypot(d[0], d[2]) + 1e-9), want = pitchOf(sub(cgp[cE], cgp[c0]));
        const lat = [Math.cos(core.charYaw), 0, -Math.sin(core.charYaw)], S = st.tailAlignFrom, n = T.length - 1;
        for (let pass = 0; pass < 2; pass++) for (let i = S; i < n; i++) {
          const b = T[i]; if (tParents[b] < 0) continue;
          const d0 = sub(gp[tE], gp[t0]), resid = (want - pitchOf(d0)) * alignW;
          if (Math.abs(resid) < 1e-3) break;
          const share = clamp(resid / (n - i) * (pass ? 1 : 1.5), -0.35, 0.35), q = qexp(scl(lat, share));
          const qq = pitchOf(qrot(q, d0)) - pitchOf(d0) >= 0 === share >= 0 ? q : qexp(scl(lat, -share));
          L[b] = qmul(qinv(gr[tParents[b]]), qmul(qq, gr[b]));
          ({ gp, gr } = fk(L, root, tOff, tParents));
        }
      }
    }
    // sleeping curl: the tail wraps round to the nose (world terms: each segment turns toward the head, then keeps
    // curving once it reaches the face); the pelvis-relative wrap is meaningless with the body rolled on its side
    const curlW = core.action === "sleep_curl" ? smoothstep(core.actW) * (core.actPhase === "hold" ? 1 : 0.5) : 0;
    const headT = names.indexOf("head");
    // the wrap's own weight: the curl's blend-in, WITHOUT curlW's halving outside the hold (at half weight in the exit it fought the floor hug:
    // 23 cm tail jumps in the get-up), released over ~0.4 s when the curl ends
    if (sleepTailWrap > 0) { const wT = core.action === "sleep_curl" ? smoothstep(core.actW) : 0, w0 = st.wrapK ?? 0;
      st.wrapK = wT >= w0 ? wT : w0 + (wT - w0) * (1 - Math.exp(-DT / 0.4)); if (st.wrapK <= 0.01) st.wrapSide = null; }
    if (sleepTailWrap > 0 && st.wrapK > 0.01 && st.tailT.length > 3) {
      const pT = names.indexOf("pelvis"), cT = names.indexOf("chest"), R = sleepTailWrap * st.s;
      const P0 = [gp[pT][0], gp[pT][2]], C0 = [gp[cT][0], gp[cT][2]], ax = [C0[0] - P0[0], C0[1] - P0[1]], aL = Math.hypot(ax[0], ax[1]) || 1, F = [ax[0] / aL, ax[1] / aL], Lt = [F[1], -F[0]];
      if (st.wrapSide == null) { const t1 = gp[st.tailT[Math.min(3, st.tailT.length - 1)]], rx = t1[0] - P0[0], rz = t1[2] - P0[1]; st.wrapSide = (rx * Lt[0] + rz * Lt[1]) >= 0 ? 1 : -1; }
      const sd = st.wrapSide;
      for (let i = 1; i < st.tailT.length; i++) {
        const j = st.tailT[i], p = tParents[j];
        const d = sub(gp[j], gp[p]), Ln = len(d);
        const q = [gp[p][0] - P0[0], gp[p][2] - P0[1]], u = clamp(q[0] * F[0] + q[1] * F[1], 0, aL), rad = [q[0] - u * F[0], q[1] - u * F[1]], r = Math.hypot(rad[0], rad[1]);
        let rh = r > 1e-6 ? [rad[0] / r, rad[1] / r] : [sd * Lt[0], sd * Lt[1]];
        const tan = [-sd * rh[1], sd * rh[0]];   // rad rotated 90 deg so that back -> side sd -> front (Lt = F rotated -90 deg)
        let w = [tan[0] + 2.5 * (R - r) / R * rh[0], tan[1] + 2.5 * (R - r) / R * rh[1]]; const wn = Math.hypot(w[0], w[1]) || 1; w = [w[0] / wn, w[1] / wn];
        const cur = unit([d[0], 0, d[2]]), k = Math.min(1, i / 3) * st.wrapK;
        const nd = unit(add(scl(cur, 1 - k), scl([w[0], 0, w[1]], k)));
        // (segments past the 2nd laid at the floor clearance the hug pass would give them: laid flat afterwards with its heading kept, the
        // segment's horizontal reach grew and the whole wrap drifted ~5 cm outward)
        const nT_ = st.tailT.length, fl_ = (0.017 + (0.009 - 0.017) * (i / (nT_ - 1)) + 0.003) * st.s;
        // (the height blends with the same weight k as the heading: laid flat at once, a raised tail dropped 15 cm in the curl's first tick)
        const ny_ = i >= 2 ? d[1] + (clamp(fl_ - gp[p][1], -Ln * 0.98, Ln * 0.98) - d[1]) * k : d[1], nh_ = i >= 2 ? Math.sqrt(Math.max(Ln * Ln - ny_ * ny_, 1e-9)) : Math.hypot(d[0], d[2]);
        const tgt = [nd[0] * nh_, ny_, nd[2] * nh_];
        L[p] = qnorm(qmul(qinv(qnorm(gr[tParents[p]])), qmul(swing(d, tgt), qnorm(gr[p]))));
        ({ gp, gr } = fk(L, root, tOff, tParents));
      }
    } else if (curlW > 0.01 && headT >= 0 && st.tailT.length > 3) {
      let prev = null;
      for (let i = 1; i < st.tailT.length; i++) {
        const j = st.tailT[i], p = tParents[j];
        const d = sub(gp[j], gp[p]), Ln = len(d), toH = sub(gp[headT], gp[p]); toH[1] = 0;
        let want = len(toH) > 0.06 * st.s ? unit(toH) : null;
        if (!want && prev) { const c = Math.cos(0.5), s_ = Math.sin(0.5); want = [prev[0] * c - prev[2] * s_, 0, prev[0] * s_ + prev[2] * c]; }
        if (!want) continue;
        const cur = unit([d[0], 0, d[2]]), k = Math.min(1, i / 4) * curlW;       // base keeps its root direction
        const nd = unit(add(scl(cur, 1 - k), scl(want, k))); prev = nd;
        const tgt = [nd[0] * Ln, d[1], nd[2] * Ln];
        L[p] = qmul(qinv(gr[tParents[p]]), qmul(swing(d, tgt), gr[p]));
        ({ gp, gr } = fk(L, root, tOff, tParents));
      }
    }
    // tail height bounds on the target skeleton, in ONE pass down the chain (each fix rotates the parent, which moves
    // only later joints, and those are fixed after): floor margin always; when sitting / lying the tail past its 2nd
    // joint also lies on the floor (<= TAIL_HUG), since a pelvis-relative curl climbs the flank (tim: "striped pole")
    // ... only while the rump is actually low (canonical pelvis <= 0.11 m full, >= 0.16 m none): gated on the posture
    // weight alone it held through the whole stand-up and ~2 s after, pulling the tail plumb as the rump rose (damian)
    // (released over >= 0.3 s: at the pelvis's own pace the release flicked the tail ~30-40 deg in 0.1 s)
    const rumpLowRaw = 1 - smoothstep(clamp((res.root[1] - 0.11) / 0.05, 0, 1));
    st.rumpLowS = (st.rumpLowS ?? rumpLowRaw) + clamp(rumpLowRaw - (st.rumpLowS ?? rumpLowRaw), -DT / 0.3, DT / 0.3);
    const rumpLow = st.rumpLowS;
    const hugW = clamp(core.stateW[1] + core.stateW[2] - (core.inter ? 1 : 0), 0, 1) * rumpLow;
    // per-joint clearance = the tail's surface radius (jack: ~1.7 cm at the base -> ~0.9 cm at the tip on tabby_v1)
    // + 0.3 cm, so its underside rests on the floor instead of sinking in (sadie: "tail grows from the floor")
    const nT = st.tailT.length;
    const tailPass = (hug) => {
      for (let i = 1; i < nT; i++) {
        const j = st.tailT[i], p = tParents[j];
        if (p < 0) continue;
        const fl = (0.017 + (0.009 - 0.017) * (i / (nT - 1)) + 0.003) * st.s, ceil = fl + (TAIL_HUG - 0.02) * st.s;
        let want = Math.max(gp[j][1], fl);
        if (hug && i >= 2 && want > ceil) want = ceil;
        if (Math.abs(want - gp[j][1]) < 1e-5) continue;
        const d = sub(gp[j], gp[p]), Ln = len(d), h = Math.hypot(d[0], d[2]) + 1e-9;
        const ny = clamp(want - gp[p][1], -Ln * 0.98, Ln * 0.98), nh = Math.sqrt(Math.max(Ln * Ln - ny * ny, 1e-9));
        // horizontal direction to lay the segment along: its own, or (when it is nearly vertical, e.g. r2's raised tail)
        // the body's backward direction; the bare own direction flipped side frame to frame (tail jumps up to ~60 deg/frame)
        const bw = qrot(qyaw(core.charYaw), [0, 0, -1]), u = smoothstep(clamp(h / (0.3 * Ln), 0, 1));
        let hx = d[0] / h * u + bw[0] * (1 - u), hz = d[2] / h * u + bw[2] * (1 - u); const hn = Math.hypot(hx, hz) || 1; hx /= hn; hz /= hn;
        L[p] = qmul(qinv(gr[tParents[p]]), qmul(swing(d, [hx * nh, ny, hz * nh]), gr[p]));
        ({ gp, gr } = fk(L, root, tOff, tParents));
      }
    };
    // partial hug blends in ROTATION space (free tail <-> fully hugged tail), then the floor clearance alone: blending joint
    // heights was so nonlinear that a smoothly fading weight still flipped the tail ~55 deg in 0.1 s (damian pass 9)
    if (hugW > 0.01 && hugW < 0.99) {
      const Lfree = L.slice(); tailPass(true);
      for (let i = 0; i < nT; i++) { const p = tParents[st.tailT[i]]; if (p >= 0) L[p] = qslerp(Lfree[p], L[p], hugW); }
      ({ gp, gr } = fk(L, root, tOff, tParents)); tailPass(false);
    } else tailPass(hugW >= 0.99);
    // a tail folded onto the floor is reached by very different joint rotations from step to step (40-107 deg on r2's
    // 12-joint relative tail), and the output interpolation between such steps made garbage in-between frames (tip 12 cm
    // under the floor, ~60 deg/frame flips). While hugging: low-pass the tail rotations across steps, then the floor again.
    const tps = st.tailT.map((j) => tParents[j]).filter((p) => p >= 0);
    if (hugW > 0.01 && st.tailLPrev) {
      tps.forEach((p, i) => { L[p] = qslerp(st.tailLPrev[i], L[p], 0.5); });
      ({ gp, gr } = fk(L, root, tOff, tParents)); tailPass(false);
    }
    st.tailLPrev = tps.map((p) => L[p].slice());
    // paw IK on the target skeleton
    const pawNames = ["fl_paw", "fr_paw", "bl_paw", "br_paw"];
    const chains = CHAINS_T, pawT = [null, null, null, null];
    // proportions: if a skeleton's legs are short for the body height we give it (e.g. Lab4D pikachu's forelegs vs the
    // hind-leg-derived scale), lower the body just enough for the stance paws to reach: hind deficit -> drop the root;
    // fore deficit -> pitch nose-down about the hips. No-op for canonical proportions.
    const sitPlantW = (cp) => st.sitPlant > 0 ? st.sitPlant * clamp(core.stateW[1], 0, 1) * (1 - smoothstep(clamp((cp[1] - 0.05) / 0.03, 0, 1))) : 0;
    if (!core.inter || core.inter === "release") {
      const need = (k) => {
        const ch = chains[k]; if (ch.some((x) => x < 0)) return 0;
        const cp0 = cgp[core.paws[k]], cRoot = cgp[core.legs[core.paws[k]][0]], tRoot = gp[ch[0]];
        const pw = k < 2 ? sitPlantW(cp0) : 0, cp = pw > 0 ? [cp0[0], cp0[1] * (1 - pw), cp0[2]] : cp0;   // planted below
        if (cp[1] > 0.03) return 0;                                           // swinging paw: no constraint
        const dx = (cp[0] - cRoot[0]) * st.s, dz = (cp[2] - cRoot[2]) * st.s, Lr = (k < 2 && pw < 0.5 ? st.foreReach : 0.97) * st.legLenT[k];   // (planted sit forepaws: the hind cap, so only a leg that can't reach leans the front)
        const vy = Math.sqrt(Math.max(Lr * Lr - dx * dx - dz * dz, 0));
        return Math.max(0, tRoot[1] - (cp[1] * st.s + st.padY[k]) - vy);
      };
      // retarget.fore_reach (damian, r2 stilt forelegs: 17-30% of fore-leg frames > 0.97 of the leg at 0.97): the stance
      // forelegs may reach only this fraction of the leg; fore_drop "root" lowers the whole body by the fore deficit (level
      // back, both girdles lower) instead of pitching the front down about the hips
      // retarget.root_drop (m, constant; damian B'): lower the whole body by a fixed per-asset amount (level back, both
      // girdles; a per-frame drop jittered), so short forelegs stand flexed
      if (st.rootDrop > 0) { root = [root[0], root[1] - st.rootDrop, root[2]]; ({ gp, gr } = fk(L, root, tOff, tParents)); }
      // retarget.walk_lift (m, opt-in; jason / tim's leg sheet: at 0.45 m/s MANN's faster walk carries the body ~1.5 cm lower
      // than its slow walk, reads "plush toy" and tears the belly cage): raise the body by up to walk_lift as the speed goes
      // 0.2 -> 0.45 m/s (target scale), standing state only, not stalking. The stance-reach caps below still clamp it.
      if (st.walkLift > 0) {
        const u = (core.locoU ?? 0) * st.s, x = clamp((u - 0.2) / 0.25, 0, 1);
        const w0 = x * x * (3 - 2 * x) * clamp(core.stateW?.[0] ?? 0, 0, 1) * (1 - clamp(Math.max(core.stalkW ?? 0, core.huntW ?? 0), 0, 1));
        // slewed (~0.5 s): following the 0.12 s speed estimate directly bobbed the body 1-1.5 cm at every play speed change
        // (play-harness root jerk +19-37%)
        const ldt = clamp((st.clock ?? 0) - (st.liftT ?? (st.clock ?? 0)), 0, 0.1); st.liftT = st.clock ?? 0;
        const w = st.liftW = (st.liftW ?? w0) + (w0 - (st.liftW ?? w0)) * (1 - Math.exp(-ldt / 0.5));
        if (w > 1e-3) { root = [root[0], root[1] + st.walkLift * w, root[2]]; ({ gp, gr } = fk(L, root, tOff, tParents)); }
      }
      const dropH = st.foreDropRoot ? Math.max(need(2), need(3), need(0), need(1)) : Math.max(need(2), need(3));
      if (core.legOpt?.has("headbend")) core.retTilt = { dropY: dropH > 1e-4 ? dropH / st.s : 0, q: null, hip: null };   // (headbend: see snoutPt)
      if (dropH > 1e-4) { root = [root[0], root[1] - dropH, root[2]]; ({ gp, gr } = fk(L, root, tOff, tParents)); }
      const dropF = Math.max(need(0), need(1));
      if ((dropF > 1e-4 || (core.legOpt?.has("dropcap") && (st.dropA ?? 0) > 1e-3)) && st.hipT >= 0 && st.shT >= 0) {   // (dropcap: also while its tilt eases out)
        const hip = gp[st.hipT], sh = gp[st.shT], span = Math.hypot(sh[0] - hip[0], sh[2] - hip[2]) + 1e-6;
        // ?legs=dropcap (kim 2026-11-20, jason / tim's W3 kit "contorted stalk turns"): while forepaws re-step (over-stretched locks, e.g.
        // a creep turning) their targets sit far off, this tilt jumped up to ~37 deg (chest 7 -> 2.6 cm on r2) and fell back in ONE frame when
        // they landed (+7 cm chest pop). Capped at 15 deg and rate-limited to 0.03 rad per frame (both ways)
        let ang = Math.asin(Math.min(dropF / span, 0.6));
        if (core.legOpt?.has("dropcap")) { ang = Math.min(ang, 0.26); st.dropA = (st.dropA ?? ang) + clamp(ang - (st.dropA ?? ang), -0.03, 0.03); ang = st.dropA; }
        const fwd = unit([sh[0] - hip[0], 0, sh[2] - hip[2]]), axis = unit(cross([0, 1, 0], fwd));
        const r0 = tParents.indexOf(-1), q = qexp(scl(axis, ang));
        // rotate the whole body about the hip point: root position and root rotation
        root = add(hip, qrot(q, sub(root, hip))); L[r0] = qmul(q, L[r0]);
        if (core.retTilt) { core.retTilt.q = q; core.retTilt.hip = [(hip[0] - st.origin[0]) / st.s, hip[1] / st.s + SH - core.supportY, (hip[2] - st.origin[2]) / st.s]; }
        ({ gp, gr } = fk(L, root, tOff, tParents));
      }
    }
    // ?legs=walkarch (kim 2026-11-27, jason / sadie's "ferret" walk): coco's own walking frames (fitted poses) vs live put the pelvis ~10 %,
    // the chest ~20 % and mid-spine ~25 % low, the real spine arching ~2.7 cm above the pelvis-chest line, the live one flat. In the walk
    // (standing state, moving, not stalking) arch the spine: spine1 / spine2 up, spine4 / spine5 down (WA_ARCH, half on the inner pair),
    // optional trunk pitch-up about the hips (WA_PITCH, 0 by default: with the arch, chest heights plateau at foreleg reach and skating rose
    // ~24 % above ~4 deg). Pairs with retarget.walk_lift for the pelvis. Foot IK re-plants after.
    if (core.legOpt?.has("walkarch") && st.hipT >= 0 && st.shT >= 0) {
      const u = (core.locoU ?? 0) * st.s, x = clamp((u - 0.1) / 0.15, 0, 1);
      const w0 = x * x * (3 - 2 * x) * clamp(core.stateW?.[0] ?? 0, 0, 1) * (1 - clamp(Math.max(core.stalkW ?? 0, core.huntW ?? 0), 0, 1));
      const wdt = clamp((st.clock ?? 0) - (st.waT ?? (st.clock ?? 0)), 0, 0.1); st.waT = st.clock ?? 0;
      const w = st.waW = (st.waW ?? w0) + (w0 - (st.waW ?? w0)) * (1 - Math.exp(-wdt / 0.4));
      if (w > 1e-3) {
        const hip = gp[st.hipT], sh = gp[st.shT], fwd = unit([sh[0] - hip[0], 0, sh[2] - hip[2]]), axis = unit(cross([0, 1, 0], fwd)), r0 = tParents.indexOf(-1);
        if (WA_PITCH > 0) { const q = qexp(scl(axis, -WA_PITCH * w)); root = add(hip, qrot(q, sub(root, hip))); L[r0] = qmul(q, L[r0]); ({ gp, gr } = fk(L, root, tOff, tParents)); }
        for (const [n, sg] of [["spine1", 1], ["spine2", 0.5], ["spine4", -0.5], ["spine5", -1]]) {
          const j = names.indexOf(n); if (j < 0) continue;
          L[j] = qmul(qinv(gr[tParents[j]]), qmul(qexp(scl(axis, -sg * WA_ARCH * w)), gr[j])); ({ gp, gr } = fk(L, root, tOff, tParents));
        }
      }
    }
    // ?legs=loafsink: sink the trunk in the loaf hold (the leg IK below folds the legs to keep the paws down)
    const LSw = core.legOpt?.has("loafsink") && core.action === "loaf" ? smoothstep(core.actW) * (core.actPhase === "hold" || core.actPhase === "swap" ? 1 : 0.5) : 0;
    if (LSw > 1e-3 && st.hipT >= 0 && st.shT >= 0) {
      const fy = (st.padY[0] + st.padY[1] + st.padY[2] + st.padY[3]) / 4, mid = (gp[st.hipT][1] + gp[st.shT][1]) / 2 - fy, d = (mid - (core.legOpt.has("loafdeep") ? LD_TRUNK : LS_TRUNK) * st.sh0) * LSw;
      if (d > 1e-4) { root = [root[0], root[1] - d, root[2]]; ({ gp, gr } = fk(L, root, tOff, tParents)); }
    }
    // bat strike on proportions with relatively shorter forelegs (r2): top up the lean by this skeleton's own reach
    // deficit (<= 6 cm), before the paw IK so the planted paws stay put
    if (core.batAim && core.toy && core.batAim.w > 0 && chains[core.batAim.k].every((x) => x >= 0)) {
      // ?legs=batlatch (tim 2026-11-27, jason; play jerk profile: a ball knocked 12 cm mid-strike snapped this lean 5.9 cm in one frame): the aim
      // point is latched when the swing starts and then slews to the ball (0.15 s), instead of following it frame by frame
      let toyC = toyR(core.toy);
      if (core.legOpt?.has("batlatch")) { const ldt = clamp((st.clock ?? 0) - (st.blT ?? (st.clock ?? 0)), 0, 0.1); st.blT = st.clock ?? 0;
        st.batTw = st.batTw ? add(st.batTw, scl(sub(toyR(core.toy), st.batTw), 1 - Math.exp(-ldt / 0.15))) : toyR(core.toy).slice(); toyC = st.batTw; }
      const ch = chains[core.batAim.k], tw = add(scl(toyC, st.s), st.origin), shp = gp[ch[0]];
      const legT = [0, 1, 2].reduce((a, i) => a + len(sub(gp[ch[i + 1]], gp[ch[i]])), 0);
      const def = len(sub(tw, shp)) - 0.97 * legT, hz = [tw[0] - shp[0], 0, tw[2] - shp[2]];
      if (def > 0 && len(hz) > 1e-6) { root = add(root, scl(unit(hz), Math.min(def, 0.06 * st.s) * core.batAim.w)); ({ gp, gr } = fk(L, root, tOff, tParents)); }
    }
    if (!(core.batAim && core.toy && core.batAim.w > 0)) { st.batTw = null; st.blT = null; }   // (batlatch: a new swing latches afresh)
    const gp0 = gp.map((p) => p.slice());                               // pre-IK (rotation-copied) joint positions
    // retarget.sit_hind_lift (jack 2026-12-21, jason; opt-in, absent = off): m (world metres) or { m, ease }. In the sit the hind foot lies flat with its bones
    // 0.4-1.5 cm over the floor, but the fur hangs up to 4 cm under them, so it sank and the floor clamp pressed it into a flat sliver (sadie #177).
    // The hind paw target rises by `m` (the ankle follows; hips, root and forelegs untouched), on its own critically damped clock (~`ease` s in / out).
    let hindUp = 0;
    if (st.sitHind) { const dtS = clamp(core.t - (st.hlClk ?? core.t), 0, 0.1), on = core.action === "sit" && core.actPhase !== "exit" && !core.jump && !core.inter ? 1 : 0; st.hlClk = core.t;
      const wn = 5.8 / Math.max(st.sitHind.ease, 0.05), n = Math.max(1, Math.ceil(dtS / 0.01)), h = dtS / n; let x = st.hlW ?? 0, v = st.hlV ?? 0;
      for (let i = 0; i < n; i++) { v += (-wn * wn * (x - on) - 2 * wn * v) * h; x += v * h; } st.hlW = x; st.hlV = v; hindUp = x > 1e-3 ? clamp(x, 0, 1) * st.sitHind.m : 0; }
    for (let k = 0; k < 4; k++) {
      const ch = chains[k]; if (ch.some((x) => x < 0) || opts.legIk === false) continue;   // legIk:false = debug (rotations only)
      // paw target: the scaled canonical paw, shifted by where this skeleton's girdle sits vs the canonical one (other
      // trunk/limb proportions, e.g. Lab4D pikachu: trunk 0.19 m vs 0.24); height from the floor. Zero shift for the tabby.
      // + a CONSTANT per-limb offset (this skeleton's girdle vs the scaled canonical girdle, at rest, turned with the
      // heading only): planted paws stay world-fixed (a girdle-relative target moved with the gait's bob/pitch = skating)
      const cp = cgp[core.paws[k]];
      let dg = qrot(qyaw(core.charYaw), st.girdleOff[k]);
      // (catstance, hind half: the hind paws CAT_HIND (canonical, x s) forward under the body, added to the girdle offset so dgfreeze
      // holds it while a paw is planted; in footIk it slid planted paws as the gait weight or the heading changed: skating x1.3-2)
      if (k >= 2 && core.legOpt.has("catstance") && !core.stalk) dg = add(dg, qrot(qyaw(core.charYaw), [0, 0, CAT_HIND * st.s]));
      // ?legs=dgfreeze (kim 2026-11-23, SKCAUSE): the girdle offset turns with the heading, so a paw footIk holds still in
      // canonical space slid on the target skeleton whenever the cat turned (zeroing it: viewer r2 skating 9.6 -> 8.4%).
      // Hold each paw's offset while its canonical paw is planted; ease to the current one (0.1 s) while it swings.
      // v2 (same day): "planted" from the canonical paw itself (on the floor, < 5 cm/s), and the crouch / lying hold's pull
      // toward the rotation-copied paw is held the same way (the action bucket: crouch_watch / pounce_wiggle holds slid there).
      // 3 seeds x 2 cats, vs default: wand -38 / -40 %, viewer -45 / -32 %, idle -22 / -12 %; root jerk identical, paw jerk p95
      // +0.1..+0.3 % (idle -38 %), 0 blow-ups; better than plock (no release steps)
      if (core.legOpt.has("dgfreeze")) {
        const F = (st.dgF ??= [null, null, null, null]), CP = (st.cpPrev ??= [null, null, null, null]);
        // planted = the canonical paw on the floor and still (footIk's locks / the actions' held paws; core.stance is not
        // updated while an action owns the legs)
        st.cpPl = st.cpPl ?? [false, false, false, false];
        st.cpPl[k] = cp[1] < 0.012 && !!CP[k] && Math.hypot(cp[0] - CP[k][0], cp[2] - CP[k][2]) / DT < 0.05; CP[k] = cp.slice();
        if (!F[k] || (core.inter && core.inter !== "release") || core.jump) F[k] = dg;
        else if (!st.cpPl[k] || len(sub(F[k], dg)) > 0.04 * st.s) {   // (> 4 cm apart: let it go, as a swing)
          const a = clamp(DT * st.sq / 0.1, 0, 1); F[k] = add(scl(F[k], 1 - a), scl(dg, a)); }
        dg = F[k];
      }
      let tgt = [cp[0] * st.s + st.origin[0] + dg[0], cp[1] * st.s + st.padY[k], cp[2] * st.s + st.origin[2] + dg[2]];
      // lying family + the static crouch holds (watch / wiggle; paws planted, no travel): not the gait, whose stance
      // paws must stay on their world spots
      const crouchHold = ["crouch_watch", "pounce_wiggle"].includes(core.action) && core.actPhase === "hold" ? smoothstep(core.actW) : 0;
      const fw = st.propW[k] * clamp(Math.max(core.stateW[2], crouchHold), 0, 1);
      if (fw > 1e-3) {
        const p0 = gp0[ch[3]], t2 = [p0[0], Math.max(p0[1], st.padY[k]), p0[2]];   // where the copied rotations put it
        // (dgfreeze: the x / z pull toward the copied-rotation paw moves with the body (crouch pivots, the wiggle): held, like the
        // girdle offset, while the canonical paw is planted; eased to the current one otherwise)
        let pull = scl(sub(t2, tgt), fw);
        if (core.legOpt.has("dgfreeze")) { const Fp = (st.fwF ??= [null, null, null, null]);
          if (!Fp[k] || !st.cpPl?.[k] || Math.hypot(Fp[k][0] - pull[0], Fp[k][2] - pull[2]) > 0.04 * st.s) Fp[k] = Fp[k] ? add(scl(Fp[k], 1 - clamp(DT * st.sq / 0.1, 0, 1)), scl(pull, clamp(DT * st.sq / 0.1, 0, 1))) : pull;
          pull = [Fp[k][0], pull[1], Fp[k][2]]; }
        tgt = add(tgt, pull);
      }
      else if (st.fwF) st.fwF[k] = null;
      // retarget.sit_plant_fore (0..1, opt-in; jason 2026-11-19, "neckless sitting pose"): in the sit family (sit / groom
      // holds and their entry / exit, stateW[1]) the forepaws near the floor go ON the floor. r2's forelegs are long for the
      // hind-leg-derived scale, so a taller canonical sit (trunk up, paws forward: r2's real sits, scripts/motion/r2_carriage.py)
      // left its canonical forepaws 2-3 cm in the air on r2 while its own forelegs reach. A paw raised to lick / bat (canonical
      // > 8 cm) is left alone.
      // (the reach check above counts these paws as planted, so a skeleton whose forelegs can't reach (coco) leans the
      // front down by its deficit instead of locking the legs straight with the paws still in the air)
      if (k < 2) { const w = sitPlantW(cp); if (w > 1e-3) tgt[1] = tgt[1] * (1 - w) + st.padY[k] * w; }
      // ?legs=sitgap (kim 2026-11-23, damian item 5: live sit vs r2's fitted Lab4D sits through the same cage: body widths within 4 %,
      // no cage squash, but the MANN dog sit puts the forepaws 2.6 cm apart (real 4.3) and splays the hind feet 7.4 cm (real 2.6)):
      // in the sit family, paws on / near the floor go to the real cat's lateral gaps about their girdle's midline, as fractions of
      // this skeleton's shoulder spacing (r2 5.7 cm: fore 0.76, hind 0.46)
      if (core.legOpt.has("sitgap") && st.shGap > 0 && st.gjF.every((j) => j >= 0) && st.gjH.every((j) => j >= 0)) {
        const lat = [Math.cos(core.charYaw), 0, -Math.sin(core.charYaw)], gj = k < 2 ? st.gjF : st.gjH;
        let wantO = [0, 0, 0];
        if (core.stateW[1] > 1e-3) {
          const mid = 0.5 * ((gp[gj[0]][0] + gp[gj[1]][0]) * lat[0] + (gp[gj[0]][2] + gp[gj[1]][2]) * lat[2]);
          const d = tgt[0] * lat[0] + tgt[2] * lat[2] - mid, want = (k % 2 === 0 ? 1 : -1) * 0.5 * st.shGap * (k < 2 ? 0.76 : 0.46);
          const w = clamp(core.stateW[1], 0, 1) * (1 - smoothstep(clamp((tgt[1] - st.padY[k] - 0.01) / 0.03, 0, 1)));
          wantO = scl(lat, (want - d) * w);
        }
        // applied as a held offset (moving it with a planted paw raised skating 20-69 %): it follows the wanted offset only while
        // the canonical paw moves anyway; a planted paw > 1 cm off re-steps (0.2 s, 2 cm lift), one paw at a time (also on the way out)
        const O = (st.sgO ??= [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]), h = DT * st.sq;
        const planted = st.cpPl ? st.cpPl[k] : tgt[1] - st.padY[k] < 0.012, S = st.sgStep;
        if (S && S.k === k) { S.t += h; const tau = clamp(S.t / 0.2, 0, 1), e = smoothstep(clamp((tau - 0.15) / 0.7, 0, 1));
          O[k] = add(scl(S.from, 1 - e), scl(wantO, e)); O[k][1] = 0.02 * Math.sin(Math.PI * tau) ** 0.6; if (tau >= 1) { O[k] = [wantO[0], 0, wantO[2]]; st.sgStep = null; } }
        else if (!planted || (core.inter && core.inter !== "release") || core.jump) O[k] = wantO.slice();
        else if (!S && Math.hypot(wantO[0] - O[k][0], wantO[2] - O[k][2]) > 0.01 * st.s) st.sgStep = { k, from: O[k].slice(), t: 0 };
        tgt = add(tgt, O[k]);
      }
      // bat strike: on the target skeleton the striking paw goes for the toy itself (the canonical paw mapped through this
      // skeleton's girdle offset missed it by several cm on other proportions)
      if (core.batApex && core.batApex.k === k && core.batApex.w > 0 && st.headT >= 0) {
        const hd = gp[st.headT], fw = qrot(qyaw(core.charYaw), [0, 0, 1]), sd = (k === 0 ? 1 : -1), lat = [fw[2] * sd, 0, -fw[0] * sd];
        let ap = [hd[0] + fw[0] * 0.04 + lat[0] * 0.05, Math.max(hd[1] - 0.01, st.padY[k] + 0.06), hd[2] + fw[2] * 0.04 + lat[2] * 0.05];
        const shp = gp[ch[0]], v = sub(ap, shp), vl = len(v), lim = 0.95 * st.legLenT[k] * st.foreReach; if (vl > lim) ap = add(shp, scl(v, lim / vl));
        const w = core.batApex.w; tgt = add(scl(tgt, 1 - w), scl(ap, w));
      }
      if (core.batAim && core.batAim.k === k && core.toy && core.batAim.w > 0) {
        const tw = add(scl(toyR(core.batAim.pt ?? core.toy), st.s), st.origin), w = core.batAim.w;   // (pt: the swing's aim, incl. a miss follow-through)
        tgt = add(scl(tgt, 1 - w), scl([tw[0], Math.max(tw[1], st.padY[k]), tw[2]], w));
      }
      // ?legs=pouncepaws (kim 2026-11-27, damian / tim play_check: at landing no forepaw was ahead of the snout, the mouth met the toy): over the
      // last 30% of a pounce leap and the landing the forepaw targets blend onto the toy (+-3 cm to each side, capped at 0.95 x the leg from the
      // shoulder), then ease out with the jump's release weight
      // (?legs=reachup: a reach is not a pounce: a lingering pounce target pulled its forepaws to the floor in the late flight, one paw left up)
      if (k === 0 && core.jump?.reach) { st.ppW = 0; st.ppOn = false; }
      if (k < 2 && core.legOpt?.has("pouncepaws") && core.toy && !core.jump?.reach && ((core.jump && (core.jump.low || st.pounceTo)) || st.ppOn)) {
        let w = 0;
        if (core.inter === "jflight" && core.jump) { w = smoothstep(clamp((core.interT / core.jump.T - 0.7) / 0.3, 0, 1)); st.ppOn = true; }
        else if (core.inter === "jland") w = 1;
        else if (core.inter === "release" && st.ppOn) w = smoothstep(core.interW);
        if (!core.inter) st.ppOn = false;
        if (k === 0) st.ppW = w;
        if (w > 1e-3) {
          const tw = add(scl(toyR(core.toy), st.s), st.origin), fw = qrot(qyaw(core.charYaw), [0, 0, 1]), sd = (k === 0 ? 1 : -1), lat = [fw[2] * sd, 0, -fw[0] * sd];
          let ap = [tw[0] + lat[0] * 0.03, st.padY[k], tw[2] + lat[2] * 0.03];
          // paws ahead of the snout: push the target along the facing to >= 3 cm past the snout (the reach cap below still applies)
          if (st.eyeT.length && st.headT >= 0) {
            const e = scl(st.eyeT.reduce((a, j) => add(a, gp[j]), [0, 0, 0]), 1 / st.eyeT.length), sn = add(e, scl(sub(e, gp[st.headT]), 0.4));
            const ahead = (ap[0] - sn[0]) * fw[0] + (ap[2] - sn[2]) * fw[2]; if (ahead < 0.03) ap = add(ap, scl([fw[0], 0, fw[2]], 0.03 - ahead));
          }
          const shp = gp[ch[0]], v = sub(ap, shp), vl = len(v), lim = 0.95 * st.legLenT[k] * st.foreReach; if (vl > lim) ap = add(shp, scl(v, lim / vl));
          tgt = add(scl(tgt, 1 - w), scl(ap, w));
        }
      }
      // (?legs=plockact: the same lock only while an authored action owns the legs, footIk's gap; when the action ends a held
      // lock eases off through the normal release)
      if (core.legOpt.has("plock")) tgt = pawLock(k, tgt, gp[ch[0]], core);
      else if (core.legOpt.has("plockact")) tgt = pawLock(k, tgt, gp[ch[0]], core, !!core.action && core.actW > 0.05);
      // ?legs=loafup: in the loaf hold the forepaws tuck under the chest (LU_TUCK ahead of the shoulder; the loaf pose had them
      // 6-7 cm ahead of the chest); the sphinx keeps its forward paws
      if (k < 2 && core.legOpt.has("loafup") && core.action === "loaf") {
        const w = smoothstep(core.actW) * (core.actPhase === "hold" || core.actPhase === "swap" ? 1 : 0.5), sh = gp[ch[0]], fw3 = [Math.sin(core.charYaw), 0, Math.cos(core.charYaw)];
        const want = add([sh[0], tgt[1], sh[2]], scl(fw3, LU_TUCK)); tgt = [tgt[0] + (want[0] - tgt[0]) * w, tgt[1], tgt[2] + (want[2] - tgt[2]) * w];
      }
      // ?legs=loafsink: forepaws folded under the chest (behind the shoulder, toward the midline, on the floor)
      if (k < 2 && LSw > 1e-3 && st.hipT >= 0 && st.shT >= 0) {
        const sh = gp[ch[0]], fw3 = [Math.sin(core.charYaw), 0, Math.cos(core.charYaw)], mx = gp[st.shT];
        const LD = core.legOpt.has("loafdeep"), lin = LD ? LD_IN : LS_IN, ltk = LD ? LD_TUCK * st.sh0 : LS_TUCK;
        const want = [sh[0] + (mx[0] - sh[0]) * lin - fw3[0] * ltk, st.padY[k], sh[2] + (mx[2] - sh[2]) * lin - fw3[2] * ltk];
        tgt = add(scl(tgt, 1 - LSw), scl(want, LSw));
      }
      if (hindUp > 0 && k >= 2) tgt = [tgt[0], tgt[1] + hindUp, tgt[2]];
      pawT[k] = tgt.slice();
      legSolve(L, gp, gr, tOff, tParents, ch, tgt, qrot(qyaw(core.charYaw), [0, 0, 1]), SIDE[k]);
      ({ gp, gr } = fk(L, root, tOff, tParents));
    }
    // retarget.hold_eye {loaf, crouch} (opt-in; damian: head targets in world terms, per cat): in the loaf / crouch holds the
    // neck lifts (or lowers) the eyes to this fraction of the skeleton's own rest shoulder height, the head counter-rotated so
    // the face keeps its world pitch (gaze / look-at). Authored head angles alone left coco's nose at the floor (its neck and
    // head sit lower on its rest than r2's)
    // ?legs=loafup (kim 2026-11-27, sadie #48 "long, low, ferret-shaped" loaf / sphinx): the eye lift also in the sphinx hold, with
    // LU_EYE x rest shoulder height when the cat sets no hold_eye (both shipped cats: none; r2's loaf eyes sat at 0.47 x its standing
    // eye height, a real loaf ~0.65); lift only (coco's sphinx eyes are already high)
    const LU = core.legOpt.has("loafup"), LS = LSw > 1e-3, HE = LS ? { loaf: LS_EYE } : (st.holdEye ?? (LU ? {} : null));
    if (HE && st.eyeT.length && st.neckT >= 0 && st.headT >= 0) {
      const which = core.action === "loaf" || (LU && core.action === "sphinx") ? "loaf" : (core.action === "crouch_watch" || core.action === "pounce_wiggle") ? "crouch" : null;
      const frac = which ? (HE[which] ?? (LU && which === "loaf" ? LU_EYE : null)) : null;
      if (frac != null) {
        const w = smoothstep(core.actW) * (core.actPhase === "hold" || core.actPhase === "swap" ? 1 : 0.5), want = frac * st.sh0;
        const lat = [Math.cos(core.charYaw), 0, -Math.sin(core.charYaw)], eyeY = () => st.eyeT.reduce((a, j) => a + gp[j][1], 0) / st.eyeT.length;
        for (let it = 0; it < 3; it++) {
          const d = (want - eyeY()) * w; if (Math.abs(d) < 0.002 || (LU && !LS && !st.holdEye && d < 0)) break;   // (loafup's default: lift only; loafsink lowers)
          const e = scl(st.eyeT.reduce((a, j) => add(a, gp[j]), [0, 0, 0]), 1 / st.eyeT.length), r = sub(e, gp[st.neckT]);
          const hz = Math.max(Math.hypot(r[0], r[2]), 0.03), th = clamp(d / hz, -0.5, 0.5);
          const headG = gr[st.headT];
          let best = null;
          for (const sg of [1, -1]) {
            const L2 = L.slice(); L2[st.neckT] = qmul(qinv(gr[tParents[st.neckT]]), qmul(qexp(scl(lat, sg * th)), gr[st.neckT]));
            const f2 = fk(L2, root, tOff, tParents); L2[st.headT] = qmul(qinv(f2.gr[tParents[st.headT]]), headG);   // keep the face's world orientation
            const f3 = fk(L2, root, tOff, tParents), ey = st.eyeT.reduce((a, j) => a + f3.gp[j][1], 0) / st.eyeT.length;
            if (!best || Math.abs(want - ey) < best.err) best = { err: Math.abs(want - ey), L2, f3 };
          }
          for (const j of [st.neckT, st.headT]) L[j] = best.L2[j]; ({ gp, gr } = best.f3);
        }
      }
    }
    // ?legs=loafsink: curl the tail round the side (yaw about world up, spread over the tail joints)
    const SWw = core.legOpt?.has("sitwrap") && core.action === "sit" ? smoothstep(core.actW) * (core.actPhase === "hold" || core.actPhase === "swap" ? 1 : 0.5) : 0;
    const TWw = Math.max(LSw, SWw), twHalf = LSw > 1e-3 ? LS_HALF : SW_HALF, twFloor = LSw > 1e-3 ? 0.025 : SW_FLOOR;
    const twMax = LSw > 1e-3 ? Math.PI / 2 : SW_MAX, twR = LSw > 1e-3 ? LS_R : SW_R;
    if (TWw <= 1e-3) st.lsSide = null;
    // ?legs=loafsink tail wrap (v3): the floor part of the tail (from the first joint within 2.5 cm of the floor) is laid along a path round
    // the side it already lies on: out to LS_HALF x rest shoulder height off the midline, then forward along the flank (heading turns from
    // sideways to forward over an arc of radius LS_HALF), blended by LSw
    if (TWw > 1e-3 && st.tailT?.length > 2 && st.hipT >= 0) {
      const n = st.tailT.length, fw = [Math.sin(core.charYaw), 0, Math.cos(core.charYaw)], lt = [Math.cos(core.charYaw), 0, -Math.sin(core.charYaw)];
      const fy = (st.padY[2] + st.padY[3]) / 2, hip = gp[st.hipT], tipW = gp[st.tailT[n - 1]];
      if (st.lsSide == null) st.lsSide = ((tipW[0] - hip[0]) * lt[0] + (tipW[2] - hip[2]) * lt[2]) >= 0 ? 1 : -1;
      const sd = st.lsSide, half = twHalf * st.sh0, k0 = st.tailT.findIndex((t) => gp[t][1] - fy < twFloor);
      if (k0 >= 0 && k0 < n - 1) {
        let arc = 0;
        for (let i = k0; i < n - 1; i++) {
          const t = st.tailT[i], c = st.tailT[i + 1], seg = len(tOff[c]); if (seg < 1e-6) continue;
          // heading: sideways until |lat| reaches half, then turning forward along an arc of radius half
          const latN = Math.abs((gp[t][0] - hip[0]) * lt[0] + (gp[t][2] - hip[2]) * lt[2]), out = arc === 0 && latN < half - twR * st.sh0;
          const ang = out ? 0 : Math.min(twMax, (arc + 1e-4) / Math.max(twR * st.sh0, 0.01));
          const hd = add(scl(lt, sd * Math.cos(ang)), scl(fw, Math.sin(ang)));
          const cur = sub(gp[c], gp[t]), want = [hd[0] * len(cur), (fy + 0.008 - gp[t][1]) * 0.5, hd[2] * len(cur)];
          const q = swing(cur, want), wq = qslerp([0, 0, 0, 1], q, TWw);
          L[t] = qmul(qinv(gr[tParents[t]]), qmul(wq, gr[t])); ({ gp, gr } = fk(L, root, tOff, tParents));
          if (!out) arc += seg;
        }
      }
    }
    // ?legs=pouncepaws: head drawn back and up over the same window (a pounce lands paws first, the head behind them)
    if ((st.ppW ?? 0) > 1e-3 && st.neckT >= 0) {
      const lat = [Math.cos(core.charYaw), 0, -Math.sin(core.charYaw)];
      L[st.neckT] = qmul(qinv(gr[tParents[st.neckT]]), qmul(qexp(scl(lat, -PP_NECK * st.ppW)), gr[st.neckT])); ({ gp, gr } = fk(L, root, tOff, tParents));
    }
    // contact flags with a height hysteresis on the rendered paw (kim 2026-11-20, jack: the DB stance flags went all-false while a paw
    // was still ~0.5 cm off the floor, flickering the paw contact shadow): on below 0.8 cm (1.2 cm while the DB says stance), off above 1.5 cm
    const contacts = [0, 1, 2, 3].map((k) => {
      const ch = chains[k]; if (ch.some((x) => x < 0)) return core.stance[k];
      const hgt = gp[ch[3]][1] - st.padY[k] - (k >= 2 ? hindUp : 0), prev = st.contactPrev?.[k] ?? !!core.stance[k];
      return prev ? hgt <= 0.015 : hgt < (core.stance[k] ? 0.012 : 0.008);
    });
    st.contactPrev = contacts;
    if (SH) { root = [root[0], root[1] + SH * st.s, root[2]]; for (let k = 0; k < 4; k++) if (pawT[k]) pawT[k] = [pawT[k][0], pawT[k][1] + SH * st.s, pawT[k][2]]; }
    return { L, root, yaw: core.charYaw, contacts, state: core.db.A.state[core.i], speed: len(core.sim.vel) * st.sq, pawT };
  }

  // Furniture clearance for the BODY (tim / jason: nav used the root point only, so a turning or pouncing cat's 0.45 m
  // body passed through a footstool leg). ctl.setObstacles([{min: [x, y, z], max: [x, y, z]}, ...]) in world metres (the
  // scene colliders the brain walks around). After each step the body capsule (tail base -> pelvis -> chest -> head,
  // radius BODY_R) is pushed out of any box it overlaps, 80% of the penetration per step, horizontally.
  // (the core is built once the DB has loaded: the wish waits on ctl and is handed over at construction)
  ctl.setWandMode = (on) => { ctl.wandWant = !!on; if (ctl.core) { ctl.core.wandLegsWant = ctl.wandWant; ctl.core.applyWandLegs(); } };
  ctl.setObstacles = (boxes) => { ctl.obstaclesW = (boxes ?? []).filter((o) => o && o.min && o.max); if (st) st.obs = null; };
  const BODY_R = 0.05;   // m (canonical): half the trunk width
  const obsCanon = () => {   // the colliders in the controller's canonical frame (also read by the start-turn side pick: core.obsC)
    if (!st.obs && ctl.obstaclesW?.length) st.obs = ctl.obstaclesW.map((o) => ({ min: [(o.min[0] - st.origin[0]) / st.s, o.min[1] / st.s, (o.min[2] - st.origin[2]) / st.s],
      max: [(o.max[0] - st.origin[0]) / st.s, o.max[1] / st.s, (o.max[2] - st.origin[2]) / st.s] }));
    return st.obs ?? null;
  };
  function bodyClearance(core) {
    if (!ctl.obstaclesW?.length || !core.lastBody || core.jump || core.inter || st.jumpPending) return;
    // walking to a jump take-off next to furniture: the push held the head off the box and the root never arrived (tim)
    if (st.jumpGoal && Math.hypot(core.charPos[0] - st.jumpGoal[0], core.charPos[2] - st.jumpGoal[2]) < 0.15 / st.s) return;
    obsCanon();
    const B = core.lastBody; let push = [0, 0];
    for (let k = 0; k + 1 < B.length; k++) for (let i = 0; i <= 4; i++) {        // sample the capsule segments
      const u = i / 4, p = [B[k][0] * (1 - u) + B[k + 1][0] * u, B[k][1] * (1 - u) + B[k + 1][1] * u, B[k][2] * (1 - u) + B[k + 1][2] * u];
      for (const o of st.obs) {
        // the box the cat is standing on (raised support, its own position inside the footprint) is its perch, backrest
        // included: a full sofa box pushed a seated cat 1.1 m out through the back (tim)
        if (core.supportY > 0.02 && core.charPos[0] > o.min[0] && core.charPos[0] < o.max[0] && core.charPos[2] > o.min[2] && core.charPos[2] < o.max[2]) continue;
        if (p[1] + BODY_R < o.min[1] || p[1] - BODY_R > o.max[1]) continue;     // above / below this box
        const x0 = o.min[0] - BODY_R, x1 = o.max[0] + BODY_R, z0 = o.min[2] - BODY_R, z1 = o.max[2] + BODY_R;
        if (p[0] <= x0 || p[0] >= x1 || p[2] <= z0 || p[2] >= z1) continue;
        const c = [[x0 - p[0], 0], [x1 - p[0], 0], [0, z0 - p[2]], [0, z1 - p[2]]].reduce((a, b) => (Math.hypot(...b) < Math.hypot(...a) ? b : a));
        // ?legs=clearvert (tim 2026-11-27, kim reviewed; coco seed 7 come-over blow-up: a sniff-walk clip lowered the chest 6 mm into the
        // slippers' padded top (9 cm box) and the nearest SIDE exit, 16 cm, shoved the root 12.7 cm in one step, 4.2 m/s): over a LOW box
        // (top < 0.2 m) a point less deep below the padded top than its side exit is over the box, not in it, so it gets no side push
        if (core.legOpt?.has("clearvert") && o.max[1] * st.s < 0.2 && (o.max[1] + BODY_R - p[1]) < Math.hypot(...c)) continue;
        if (Math.hypot(...c) > Math.hypot(...push)) push = c;                    // deepest penetration wins
      }
    }
    if (Math.hypot(...push) < 1e-4) return;
    const d = [push[0] * 0.8, 0, push[1] * 0.8];
    core.charPos = add(core.charPos, d); core.sim.pos = add(core.sim.pos, d);
    ctl.clearancePushes = (ctl.clearancePushes ?? 0) + 1;
  }

  ctl.update = (dt, input = {}) => {   // (input may be extended below)
    if (!st) {   // not loaded yet: rest pose
      return { rotations: new Float32Array(ctl.joints.length * 4).map((_, k) => (k % 4 === 3 ? 1 : 0)), root: tRestW[0] ?? [0, 0, 0], rootYaw: 0, arrived: false, tag_active: "loading", contacts: [1, 1, 1, 1] };
    }
    // finite guard (tim 2026-11-27, pepe's browser NaN: an auto-wand bug sent a NaN reach_target; the pounce jumped to it and the root stayed NaN
    // for the rest of the session): non-finite goal / target vectors from the brain are dropped (counted in ctl.nonFiniteInputs)
    { const fin = (v) => Array.isArray(v) && v.every(Number.isFinite); let bad = 0;
      for (const k of ["locomotion_goal", "reach_target", "look_target", "toy", "desired_facing"]) if (input[k] != null && !fin(input[k])) { input = { ...input, [k]: undefined }; bad++; }
      if (input.jump?.to && !fin(input.jump.to)) { input = { ...input, jump: undefined }; bad++; }
      if (bad) ctl.nonFiniteInputs = (ctl.nonFiniteInputs ?? 0) + bad; }
    const core = ctl.core;
    st.clock = (st.clock ?? 0) + dt;
    // toy-centric play (sadie #2): while a play tag is active, the toy (reach_target, else look_target) drives the head,
    // in-place re-facing, the stalk goal, the pre-pounce wiggle and the pounce target
    const tagLow = `${input.motion_tag ?? ""} ${input.action ?? ""}`.toLowerCase();
    const play = /play|stalk|wiggle|pounce|\bbat\b|_bat|swat|crouch|hunt/.test(tagLow);
    const toyW = play ? (input.reach_target ?? input.toy ?? input.look_target ?? null) : null;
    core.toy = toyW ? [(toyW[0] - st.origin[0]) / st.s, (toyW[1] ?? 0) / st.s, (toyW[2] - st.origin[2]) / st.s] : null;
    core.tcPlay = input.action === "PLAY";   // (retarget.tail_crouch_still scope: the blinded PLAY crouch / bat only)
    // ?legs=reachup trigger (world m): in PLAY, the toy above the head top (head joint + 3 cm) by > 3 cm, within 0.5 m (xz) of the chest, IN FRONT of the
    // chest (never at a toy behind the cat: the knot case), from a still play state; on the floor, not mid-jump; >= 2.5 s apart
    if (core.legOpt?.has("reachup")) {
      // (the brain's toy is pinned to the floor: the height comes from input.wand_pos, the wand's own 3D position, passed by main.js / brain_loop)
      // (core.lastBody is canonical: to world, as the wand: x s + origin; coco's scale / origin made the canonical points read as "far" / "behind")
      const W_ = (p) => p ? [p[0] * st.s + st.origin[0], p[1] * st.s, p[2] * st.s + st.origin[2]] : null;
      const tw = input.wand_pos ?? null, R = (st.reach ??= { last: -1e9, wasHigh: false, n: 0 }), hd = W_(core.lastBody?.[3]), ch = W_(core.lastBody?.[2]), ty = tw ? tw[1] : null;
      // (jason: ~60-75 % of raises, varied, not every one) one draw per raise against a per-cat probability (0.60-0.75 from the cat's scale), its own
      // deterministic hash (no shared generator touched); a raise that doesn't draw a reach stays a watch / track (the brain holds still either way)
      const frac = (x) => x - Math.floor(x), pCat = 0.6 + 0.15 * frac(Math.sin(st.s * 7919.13) * 43758.5453);
      const high = tw && hd ? ty > hd[1] + 0.06 : false; if (high && !R.wasHigh) { R.n++; R.go = frac(Math.sin(R.n * 12.9898 + st.s * 78.233) * 43758.5453) < pCat; } R.wasHigh = high;
      if (high && ch && input.action === "PLAY" && !core.jump && !core.inter && Math.abs(core.supportY) < 1e-3 && core.t - R.last >= 2.5) {
        // (in front of the BODY, pelvis -> chest: in bat / crouch holds core.charYaw is off the body axis and called 57 % of in-front toys "behind")
        const pv = W_(core.lastBody[1]), dxz = Math.hypot(tw[0] - ch[0], tw[2] - ch[2]), inFront = (tw[0] - ch[0]) * (ch[0] - pv[0]) + (tw[2] - ch[2]) * (ch[2] - pv[2]) > 0;
        // any raised toy counts, moving or held (at most one reach per 2.5 s); only from a still play state:
        // never into a pounce / gather / stalk or a walk request (those overrode the rear: the pounce took the jump, the walk the pose)
        const tagR = input.motion_tag ?? "", still = !["pounce", "crouch_gather", "stalk", "butt_wiggle", "walk", "trot", "run"].includes(tagR) && !((input.desired_speed ?? 0) > 0.02) && !input.jump;
        if (dxz <= 0.5 && inFront && still && R.go) { const hi = ty >= 0.4; core.startReach([(tw[0] - st.origin[0]) / st.s, ty / st.s, (tw[2] - st.origin[2]) / st.s], (hi ? 0.17 : 0.08) / st.s, hi); R.last = core.t;
          (ctl.reachLog ??= []).push({ t: +core.t.toFixed(2), ts: typeof globalThis.__tNow === "number" ? +globalThis.__tNow.toFixed(3) : null, ty: +ty.toFixed(3), dxz: +dxz.toFixed(2), hi });
          if (ctl.reachLog.length === 1 && typeof process !== "undefined" && process.on) process.on("exit", () => console.error("REACHLOG " + JSON.stringify(ctl.reachLog))); } }
    }
    const lkW = play ? input.look_target ?? null : null;   // the real toy when the brain aims a strike off it (a miss)
    core.lookT = lkW ? [(lkW[0] - st.origin[0]) / st.s, (lkW[1] ?? 0) / st.s, (lkW[2] - st.origin[2]) / st.s] : null;
    if (toyW && /stalk/.test(tagLow) && !input.locomotion_goal) {      // stalk straight at the toy, stop ~30 cm short
      const here0 = add(scl(core.charPos, st.s), st.origin), dx = toyW[0] - here0[0], dz = toyW[2] - here0[2], dd = Math.hypot(dx, dz) || 1;
      const stop = Math.max(0, dd - 0.30 * st.s);
      input = { ...input, locomotion_goal: [here0[0] + dx / dd * stop, 0, here0[2] + dz / dd * stop], desired_speed: input.desired_speed || 0.15 };
    }
    if (toyW) {         // during play the toy IS the facing target (the brain's desired_facing would make the crouch re-face away)
      const here1 = add(scl(core.charPos, st.s), st.origin), fx = toyW[0] - here1[0], fz = toyW[2] - here1[2];
      if (Math.hypot(fx, fz) > 0.05) input = { ...input, desired_facing: [fx, fz] };
    }
    if (/wiggle/.test(tagLow)) st.lastWigT = st.clock;
    if (/pounce/.test(tagLow) && toyW) {                                  // always wiggle ~0.8 s before the leap
      // ... unless the brain's own wiggle just ran (within 0.3 s): a second 0.8 s wiggle delayed the leap ~1 s (tim, seed 13)
      if (st.pounceStart == null) st.pounceStart = st.clock - (st.clock - (st.lastWigT ?? -1e9) < 0.3 ? 0.8 : 0);
      if (st.clock - st.pounceStart < 0.8) input = { ...input, motion_tag: "butt_wiggle", reach_target: undefined };
    } else st.pounceStart = null;
    // behaviour -> canonical-space command (positions / s, speeds / sqrt(s))
    let stateIdx = tagToState(input.motion_tag, input.action);
    // (realsit: while the real-sit crossfade is on, MM stays on sit frames; a stand request first fades the held pose back in. Also in
    // core.step below: a walk request set its state to 0 and MM jumped to a standing clip mid fade-back, root 7 -> 19 -> 7 cm)
    if (core.rsW > 0 && core.action === "sit") stateIdx = 1;
    let dvel = [0, 0, 0], dyaw = core.sim.yaw, dist = 0;
    const here = add(scl(core.charPos, st.s), st.origin);
    if (input.locomotion_goal && (input.desired_speed ?? 0) > 0) {
      const g = input.locomotion_goal, dx = g[0] - here[0], dz = g[2] - here[2];
      dist = Math.hypot(dx, dz);
      const spT = Math.min(input.desired_speed, 1.2 * Math.max(0, dist - 0.05));
      if (dist > 0.08 && spT > 0.02) { const u = spT / st.sq; dvel = [dx / dist * u, 0, dz / dist * u]; dyaw = Math.atan2(dx, dz); }
    }
    if (len(dvel) < 1e-6 && input.desired_facing) dyaw = Math.atan2(input.desired_facing[0], input.desired_facing[1]);
    const ev = input.events_out ?? [];
    const held = input.action === "HELD" || input.held === true;
    if (held) dvel = [0, 0, 0];
    st.interCmd = { held, drop: ev.includes("righting") || ev.includes("drop") || input.dropped === true,
      squirm: ev.includes("squirm"), air: input.air ?? null,
      relocate: input.relocate ? [(input.relocate[0] - st.origin[0]) / st.s, (input.relocate[1] ?? 0) / st.s,
                                  (input.relocate[2] - st.origin[2]) / st.s] : null };
    core.desiredYaw = input.desired_facing ? Math.atan2(input.desired_facing[0], input.desired_facing[1]) : null;
    core.tailUp = (core.tailUp ?? 0) + ((input.tail_up ?? 0) - (core.tailUp ?? 0)) * (1 - Math.exp(-dt / 0.3));
    if (input.tail_side) core.tailSide = Math.sign(input.tail_side);
    core.strikeWait = !!(core.strike && input.strike_wait);
    const toyP = input.look_target ?? input.reach_target;   // the toy itself (reach_target carries the brain's miss offsets, which jump)
    if (toyP && st.prevRT && dt > 0) {   // toy velocity (world m/s), low-passed: the strike pounce leads the toy
      const v = [(toyP[0] - st.prevRT[0]) / dt, 0, (toyP[2] - st.prevRT[2]) / dt], a = 1 - Math.exp(-dt / 0.2);
      st.toyVel = len(v) < 3 ? add(st.toyVel ?? [0, 0, 0], scl(sub(v, st.toyVel ?? [0, 0, 0]), a)) : st.toyVel;
    } else if (!toyP) st.toyVel = null;
    st.prevRT = toyP ? toyP.slice() : null;
    // strike: the gather turns the body to face the toy at once (> 8 deg, no commit delay); the swipe never pivots (jason pass 3)
    core.noPivot = core.strike && /\bbat\b/.test((input.motion_tag ?? "").toLowerCase());
    core.gatherPivot = core.strike && /crouch_gather/.test((input.motion_tag ?? "").toLowerCase());
    core.turnFirst = !!input.turn_first; core.obsC = core.turnFirst || core.legOpt.has("startturn") ? obsCanon() : null; core.obsHB = core.legOpt.has("headbend") ? obsCanon() : null; core.obsPC = core.legOpt.has("pivotclear") ? obsCanon() : null; core.pcH = PC_H / st.s; core.pcM = PC_M / st.s; core.hbM = (+(opts.hbM ?? 0.10) || 0.10) / st.s; core.hbTrials = Math.max(1, Math.round(+(opts.hbTrials ?? HB_TRIALS) || HB_TRIALS)); core.stalk = /stalk/.test(`${input.motion_tag ?? ""} ${input.action ?? ""}`.toLowerCase()); core.loco = input.action == null || input.action === "LOCOMOTE";   // (freach: plain locomotion only)
    // hand point while held (world): the controller hangs the cat from it (no viewer-side lift needed)
    core.holdPoint = input.hold_point ? [(input.hold_point[0] - st.origin[0]) / st.s, input.hold_point[1] / st.s,
                                         (input.hold_point[2] - st.origin[2]) / st.s] : null;   // which flank the tail wraps along when sitting/lying
    // pounce (play): a short leap onto input.reach_target (25-45 cm), once per pounce bout (after the wiggle above)
    const tagLow2 = `${input.motion_tag ?? ""} ${input.action ?? ""}`.toLowerCase();
    if (/pounce/.test(tagLow2) && input.reach_target && !input.jump && !held && !core.strike) {   // (strike: the lunge-pin action, no jump)
      if (!st.pounceTo) {
        let rt = input.reach_target;
        // strike: aim where the toy will be on landing (jason): its velocity (from reach_target updates) x (wind-up + flight),
        // at most 30 cm of lead
        if (core.strike && st.toyVel) { const lead = clamp(0.3 + 0.3, 0, 1); let ld = scl(st.toyVel, lead); const ll = len(ld); if (ll > 0.3) ld = scl(ld, 0.3 / ll); rt = add(rt, [ld[0], 0, ld[2]]); }
        const dx = rt[0] - here[0], dz = rt[2] - here[2], dd = Math.hypot(dx, dz) || 1;
        // land with the FOREPAWS on the toy: the body (pelvis) stops ~one pelvis-to-forepaw length short of it
        const reachF = (core.restFwdPaw ?? 0.28) * st.s;
        // the leap moves the character reference point, which sits behind the pelvis (r2: ~14 cm in the crouch): take that
        // offset off too, or the fore paws land past the toy (kim 2026-11-19 trace: pelvis 14 cm from the toy at touchdown)
        const pOff = st.lastRootW ? Math.max(0, ((st.lastRootW[0] - here[0]) * dx + (st.lastRootW[2] - here[2]) * dz) / dd) : 0;
        // ?legs=pounceaim (tim 2026-11-27, damian: every play-bout leap measured 0.44-0.45 m, the 0.45 cap, and landed the fore paws 10-15 cm
        // short of the toy from the 0.7-0.9 m pounce stand-off): the leap is aimed (the reference-point offset taken off as in the strike path)
        // and may reach 0.6 m (0.9 m leaps flew at 3.2-3.4 m/s, past the blow-up line; damian: a pounce is 0.3-0.5 m)
        const aim = core.legOpt?.has("pounceaim"), L = clamp(dd - reachF - (core.strike || aim ? pOff : 0) - (core.legOpt?.has("pouncepaws") ? PP_BACK * st.s : 0) - (core.legOpt?.has("pounceland") ? (st.plBack ?? PL_BACK) * st.s : 0), 0.08, aim ? 0.6 : 0.45);   // already close after a stalk: a small hop
        let Lc = L;
        // ?legs=pounceclear (tim 2026-11-27, play-bout gate: every pounce -> stand blow-up traced to a leap that landed the body INSIDE a furniture
        // box (coco s7 35 s: the "plant" box); the clearance push is off during the jump, then ejected the body ~0.5 m in 2 ticks, 4-7 m/s):
        // the leap is shortened (3 cm steps) until the landed body (the reference point -5 cm .. +45 cm along the leap, 5 cm radius, 0.05-0.3 m
        // up) clears every collider; under 8 cm it becomes a hop in place. Only the landing is checked, not the flight path (a leap can still
        // arc through a low box mid-air; kim's review: acceptable for now)
        if (core.legOpt?.has("pounceclear") && ctl.obstaclesW?.length) {
          const ux = dx / dd, uz = dz / dd, R = BODY_R * st.s;
          const hit = (Lx) => ctl.obstaclesW.some((o) => o.max[1] > 0.05 && o.min[1] < 0.3 && [-0.05, 0.05, 0.15, 0.25, 0.35, 0.45].some((k) => { const px = here[0] + ux * (Lx + k * st.s), pz = here[2] + uz * (Lx + k * st.s);
            return px > o.min[0] - R && px < o.max[0] + R && pz > o.min[2] - R && pz < o.max[2] + R; }));
          while (Lc >= 0.08 && hit(Lc)) Lc -= 0.03;
          if (Lc < 0.08) Lc = 0;
          ctl.pounceClamps = (ctl.pounceClamps ?? 0) + (Lc < L && Lc > 0 ? 1 : 0); ctl.pounceHops = (ctl.pounceHops ?? 0) + (Lc === 0 ? 1 : 0);
        }
        st.pounceTo = [here[0] + dx / dd * Lc, core.supportY * st.s, here[2] + dz / dd * Lc];
      }
      input = { ...input, jump: { to: st.pounceTo } };
    } else if (!/pounce/.test(tagLow2)) st.pounceTo = null;
    // perch safety net (kim 2026-12-24, jason; opts.perchFix, set by the light app's &interact=1 mind only): standing on a raised support whose root xz has left every collider
    // footprint (tommy v6 room B s4: PLAY walked him off the sofa front and he stood on air 0.53 m up for 70 s) -> hop down to the floor 0.1 m ahead, through the normal jump request
    if (opts.perchFix && !held) {
      if (!st.netTo && !core.jump && !core.reloc && !core.heldRoot && (!core.inter || core.inter === "release") && core.supportY > 0.04 / st.s && ctl.obstaclesW?.length) {
        const m = 0.05 / st.s, c = core.charPos, on = (obsCanon() ?? []).some((o) => o.max[1] >= core.supportY - 0.15 / st.s && c[0] > o.min[0] - m && c[0] < o.max[0] + m && c[2] > o.min[2] - m && c[2] < o.max[2] + m);
        if (!on) { st.netTo = [c[0] * st.s + st.origin[0] + 0.1 * Math.sin(core.charYaw), 0, c[2] * st.s + st.origin[2] + 0.1 * Math.cos(core.charYaw)]; ctl.perchNetHops = (ctl.perchNetHops ?? 0) + 1; console.warn("perch net: off the support footprint, hop down", st.netTo.map((v) => +v.toFixed(3))); }
      }
      if (st.netTo) { if (!core.jump && core.supportY < 0.005 / st.s) st.netTo = null; else input = { ...input, jump: { to: st.netTo }, locomotion_goal: null }; }
    }
    // opts.perchFix (kim 2026-12-24, jason/jack post-freeze): a carry or a relocate forgets the last jump, so asking again for the same
    // takeoff -> seat hop (same key) starts it instead of reporting it done at once ("clean hop-up miss": surface = seat, him on the floor)
    if (opts.perchFix && (held || core.reloc || core.heldRoot) && (core.jumpDone || st.lastJumpKey !== "-")) { core.jumpDone = null; st.lastJumpKey = "-"; }
    // (the canonical take-off the body clearance leaves alone: the locomotion goal while a jump is requested)
    st.jumpGoal = input.jump?.to && input.locomotion_goal ? [(input.locomotion_goal[0] - st.origin[0]) / st.s, 0, (input.locomotion_goal[2] - st.origin[2]) / st.s] : null;
    if (input.jump?.to && !held) {            // off-mesh link: jump once to `to` (world), report arrived when done
      const key = input.jump.to.map((x) => x.toFixed(3)).join(",");
      if (!core.jump && core.jumpDone !== key && (st.lastJumpKey !== key || !core.jumpDone)) {
        // from a sit / lie: stand up first (the action exits because wantAct is null while a jump is pending), THEN the
        // whole wind-up; started at once, the crouch + wiggle ran during the stand-up and the cat floated up out of the sit
        // (sadie #3, r2 sofa hop)
        const to0 = [(input.jump.to[0] - st.origin[0]) / st.s, input.jump.to[1] / st.s, (input.jump.to[2] - st.origin[2]) / st.s];
        const fromCrouch = core.action && core.actions[core.action]?.base === "crouch" && ["hold", "swap"].includes(core.actPhase)
          && /pounce/.test(tagLow2) && Math.abs(to0[1] - core.supportY) < 0.05;
        if (fromCrouch) { core.startJump(to0, key, 0.3, core.strike); if (core.jump && st.pounceTo) core.jump.pounce = true; core.holdActForJump = true; st.lastJumpKey = key; st.jumpPending = false; }   // already crouched: no stand-up, short wind-up
        else if (core.action) st.jumpPending = true;
        else {
          const to = [(input.jump.to[0] - st.origin[0]) / st.s, input.jump.to[1] / st.s, (input.jump.to[2] - st.origin[2]) / st.s];
          core.startJump(to, key, null, core.strike && /pounce/.test(tagLow2)); if (core.jump && st.pounceTo) core.jump.pounce = true; st.lastJumpKey = key; st.jumpPending = false;
        }
      }
      dvel = [0, 0, 0];
    } else st.jumpPending = false;
    // rolling entry: the brain tells us what it will ask for on arrival (input.then_action, a motion tag); for a sit /
    // lie entered from a stand, start it during the last slow strides instead of stopping first (backlog walk -> sit)
    // (sitpause: no rolling entry into the sit family; the walk stops first, see the hold before setAction)
    const rollAct0 = input.then_action && input.locomotion_goal && opts.rollingEntry !== false ? tagToAction(input.then_action, null) : null;
    const rollAct = rollAct0 && core.legOpt.has("sitpause") && (ACT_STATE[rollAct0] ?? 0) >= 1 ? null : rollAct0;
    const rsp = rollAct ? core.actions[rollAct] : null;
    if (rsp && !core.action && !core.inter && !core.jump && !held && ROLL_CLIPS.has(rsp.enter_clip) && core.transitions?.[rsp.enter_clip]) {
      const v = len(core.sim.vel), g = input.locomotion_goal;                         // canonical units / s
      const gC = [(g[0] - st.origin[0]) / st.s, 0, (g[2] - st.origin[2]) / st.s];
      const dC = Math.hypot(gC[0] - core.charPos[0], gC[2] - core.charPos[2]);
      const head = Math.abs(wrap(Math.atan2(gC[0] - core.charPos[0], gC[2] - core.charPos[2]) - core.charYaw));
      const tf = input.then_facing, yaw1 = tf && Math.hypot(tf[0], tf[1]) > 1e-6 ? Math.atan2(tf[0], tf[1]) : null;
      const turn = yaw1 == null ? 0 : Math.abs(wrap(yaw1 - core.charYaw));
      // within ~0.6 s of the goal at the current pace (more room for a turn), still walking, heading at it, and the
      // final facing within ~100 deg of the heading (else stop, turn in place, sit)
      if (v > 0.05 && turn < 1.75 && dC < clamp(0.6 * v + 0.12 * turn, 0.08, 0.4) && (dC < 0.04 || head < 0.5)) core.startRoll(rollAct, gC, v, yaw1);
    }
    const rolling = core.rollAct && core.action === core.rollAct && (!input.motion_tag || tagToAction(input.then_action, null) === core.rollAct
      || tagToAction(input.motion_tag, input.action) === core.rollAct);
    // a stalk that isn't moving (no goal, or arrived) is a crouched freeze, not a stand (tim's probe: 251 of 553 PLAY frames
    // stood at 0.187 m with the tail up while the brain held "stalk"): the crouch_watch hold, with its crouched pivot
    const stalkHold = /^stalk/.test((input.motion_tag ?? "").toLowerCase()) && len(dvel) === 0;   // (with or without a toy position: tim's probe had 46 frozen-stalk frames standing up without one)
    let wantAct = rolling ? core.rollAct : len(dvel) > 0 || held || core.jump || st.jumpPending ? null : stalkHold ? "crouch_watch" : tagToAction(input.motion_tag, input.action);
    if (core.strike && !rolling && !(len(dvel) > 0 || held || core.jump || st.jumpPending)) {   // strike: sit for the gather, tap from the sit, lunge-pin for the pounce
      const tg = (input.motion_tag ?? "").toLowerCase();   // ("pounce" itself maps to no action: the pin is requested here)
      // (already crouched: gather + tap from the crouch; crouch -> sit went crouch -> STAND -> sit-down, the stand tim saw)
      const crouched = !!core.action && core.actions[core.action]?.base === "crouch" && core.action !== "pin";
      // (tim v5: a crouch tap hid the paw under the lowered head; always the upright sit now, entered from a crouch by an in-place swap)
      void crouched; if (/crouch_gather/.test(tg)) wantAct = "sit"; else if (wantAct === "bat") wantAct = "bat_sit"; else if (/^pounce/.test(tg)) wantAct = "pin";
    }
    if (wantAct !== st.lastWant) { core.oneShotDone = false; st.lastWant = wantAct; }
    // ?legs=sitpause (kim 2026-11-23, sadie #25: "a fraction of a second from moving to fully sat, no little pause or shuffle of the back
    // feet first"): a sit / lie request is held as a stand until the cat has been still for SITPAUSE_S (the walk ends, a beat, then the
    // pre-blend's sequential hind steps, sitstep, read as the shuffle); its rolling entry is off
    let pausePlant = false, inPause = false;
    if (core.legOpt.has("sitpause") && wantAct && (ACT_STATE[wantAct] ?? 0) >= 1 && !core.action) {
      if (len(core.sim.vel) > 0.03) core.lastMoveT = core.t;
      // (the MM state follows the hold: with the "sit" tag still driving it, the search played a sitting clip and the root fell to
      // 2.5 cm before the action took over, then popped back to 21 cm: brain_loop blow-ups)
      // (v2, sadie #32 coco: "the wait is filled with forepaw hops": the stand clips MM switches between during the pause re-step
      // their paws, both forepaws up together on coco. Once stopped (0.1 s), footIk plants every paw the clip lifts: pausePlant)
      // (v3, tim #36 unblind: in the browser the pause turns the cat to its sit facing (+37 deg) and the in-place turn kept the speed
      // above 3 cm/s, so the stillness clock never ran and the plant stayed off: two slow 2-5 cm paw lifts. The plant now starts
      // 0.1 s into the pause whatever the speed; turning re-steps planted paws as quick low dabs, relock 2 cm)
      if (core.t - (core.lastMoveT ?? -1e9) < SITPAUSE_S) { wantAct = null; stateIdx = 0; core.pauseT0 ??= core.t; pausePlant = core.t - core.pauseT0 > 0.1; inPause = true; }
    }
    if (!inPause) core.pauseT0 = null;
    core.pausePlant = pausePlant;
    core.setAction(core.oneShotDone ? null : wantAct);
    // per-tag trajectory spring (damian): lag in a chase / when called over reads broken, snappy turns while stalking or
    // approaching read dog-like. PLAY (not stalk) + greeting: short; stalk + plain approach: long; else middle. The halflives
    // ease over ~0.3 s so a tag change never jumps. Default on (damian + jason, 2026-11-18: heading in play 70 -> 96% in
    // 0.5 s, crouch 78 -> 75%, transitions / jerk no worse, blind A/B no regression); opts.tagSpring: false (or an explicit
    // opts.simHalflife) = the fixed halflives (default 0.3 / 0.25).
    if (opts.tagSpring ?? !opts.simHalflife) {
      const tg = (input.motion_tag ?? "").toLowerCase(), play = input.action === "PLAY" || /play|pounce|bat|chase/.test(tg);
      const want = /stalk/.test(tg) || (opts.tagSpring === "watchSlow" && /watch/.test(tg)) ? SPRING.slow : play || input.greeting ? SPRING.fast : input.locomotion_goal ? SPRING.slow : SPRING.mid;
      const a = 1 - Math.exp(-dt / 0.3);
      core.simHL = core.simHL.map((h, i) => h + (want[i] - h) * a);
    }
    // fixed 30 Hz canonical steps; canonical time runs 1/sqrt(s) as fast (geometric similarity)
    st.acc += dt / st.sq;
    let steps = 0;
    while (st.acc >= DT && steps < 4) {
      core.interact(st.interCmd, DT);
      st.interCmd = { ...st.interCmd, drop: false, squirm: false, relocate: core.reloc ? null : st.interCmd.relocate };
      const turning = core.actReq && !core.action;     // turning to face before an action starts: search standing frames
      // between two postures (an action exiting / blending out) MM searches STANDING frames: with the next tag already "loaf"
      // it picked lying frames and the blend-out sank to 0.08 m before the loaf entry stood the cat back up
      const between = core.action && (core.actPhase === "unswap" || core.actPhase === "exit" || core.actPhase === "post");
      st.prev = st.cur; st.cur = retarget(core.step(dvel, dyaw, core.rsW > 0 && core.action === "sit" ? 1 : len(dvel) > 0 || turning || between ? 0 : stateIdx)); st.acc -= DT; steps++;
    }
    if (steps === 4) st.acc = 0;
    if (steps > 0) bodyClearance(core);
    const a = clamp(st.acc / DT, 0, 1), J = ctl.joints.length;
    const rot = new Float32Array(J * 4);
    const Lint = st.prev.L.map((q, t) => qslerp(q, st.cur.L[t], a));
    const root = [0, 1, 2].map((d) => st.prev.root[d] + (st.cur.root[d] - st.prev.root[d]) * a);
    // between two canonical steps (skeletons not at canonical scale, e.g. r2: canonical time runs 1/sqrt(s) as fast) the
    // output interpolates joint rotations, which does NOT keep a planted paw on its spot: r2 skated 37% at 0.7 m/s (tabby
    // 9%; sadie: "treadmill walk"). Paws planted in both steps on (nearly) the same spot are re-solved onto it.
    if (a > 1e-3 && a < 1 - 1e-3 && st.prev.pawT && st.cur.pawT) {
      const fwd = qrot(qyaw(st.prev.yaw + wrap(st.cur.yaw - st.prev.yaw) * a), [0, 0, 1]);
      for (let k = 0; k < 4; k++) {
        const ch = CHAINS_T[k], p0 = st.prev.pawT[k], p1 = st.cur.pawT[k];
        if (!st.prev.contacts[k] || !st.cur.contacts[k] || !p0 || !p1 || ch.some((x) => x < 0) || len(sub(p0, p1)) > 0.02 * st.s) continue;
        const { gp, gr } = fk(Lint, root, tOff, tParents);
        legSolve(Lint, gp, gr, tOff, tParents, ch, add(scl(p0, 1 - a), scl(p1, a)), fwd, SIDE[k]);
      }
    }
    let k = 0;
    for (let t = 0; t < names.length; t++) {
      if (st.map[t] < 0 && !st.extra.has(t)) continue;
      rot.set(Lint[t], k * 4); k++;
    }
    const moving = len(core.sim.vel) > 0.05;
    const settled = !moving && (core.action ? core.actW >= 1 : core.db.A.state[core.i] === stateIdx || (wantAct === "stretch" && core.oneShotDone));
    let arrived = !input.locomotion_goal || (dist < 0.15 && !moving);
    if (input.jump?.to) arrived = !core.jump && core.jumpDone === st.lastJumpKey;
    // opts.perchFix: ctl.jumpInfo = { key, state: pending | started | done | refused, t, reason } for the light mind (jack): it re-issues on
    // "refused" (asked, not started after 3 s) and takes a jump waypoint as done only on "done" with its key
    if (opts.perchFix && input.jump?.to) {
      const k = input.jump.to.map((x) => x.toFixed(3)).join(","), J = ctl.jumpInfo?.key === k ? ctl.jumpInfo : null;
      if (core.jump?.key === k) ctl.jumpInfo = { key: k, state: "started", t: J?.state === "started" ? J.t : core.t, reason: null };
      else if (!core.jump && core.jumpDone === k && st.lastJumpKey === k) ctl.jumpInfo = { key: k, state: "done", t: J?.state === "done" ? J.t : core.t, reason: null };
      else if (!J || J.state === "done" || J.state === "started") ctl.jumpInfo = { key: k, state: "pending", t: core.t, reason: null };
      else if (J.state === "pending" && core.t - J.t > 3) ctl.jumpInfo = { key: k, state: "refused", t: core.t, reason: held ? "held" : core.jump ? "other_jump" : core.action ? "action" : core.inter ? "inter" : "stale" };
    }
    const stName = ["stand", "sit", "lie"][st.cur.state] ?? "stand";
    let tag = st.cur.state === 0 ? (st.cur.speed > 0.8 ? "trot" : st.cur.speed > 0.05 ? "walk" : "stand") : stName;
    if (core.action && core.actW > 0.5) tag = core.action;
    if (core.inter && core.interW > 0.5) tag = core.inter === "release" ? "land" : core.inter;
    if (core.jump) tag = "jump";
    const clipName = core.clipNames ? core.clipNames[core.db.A.clip[core.i]] : null;   // DB clip being played (debug)
    // safety net (tim 2026-11-27, jason): a non-finite root never reaches the renderer or the next step. The reference point / spring go back to
    // the last finite frame, any jump / interaction is dropped, the last good output is returned, and it's counted in ctl.nonFiniteRoots
    if (!root.every(Number.isFinite) || !core.charPos.every(Number.isFinite)) {
      ctl.nonFiniteRoots = (ctl.nonFiniteRoots ?? 0) + 1; if (ctl.nonFiniteRoots === 1) console.warn("mm_controller: non-finite root, restored the last finite state");
      if (st.lastGood) { core.charPos = st.lastGood.cp.slice(); core.charYaw = st.lastGood.yaw; core.sim.pos = st.lastGood.cp.slice(); core.sim.vel = [0, 0, 0]; core.sim.acc = [0, 0, 0]; core.sim.yaw = st.lastGood.yaw; core.sim.angvel = 0; if (st.lastGood.sy != null) core.supportY = st.lastGood.sy; }
      // (kim's review: the jump request is dropped too, or a brain still tagging "pounce" re-requests the same jump next tick)
      core.jump = null; core.inter = null; core.interT = 0; st.pounceTo = null; st.jumpPending = false;
      if (st.lastOut) return { ...st.lastOut, nonFinite: true };
    } else {   // (kim: the support height only from grounded frames: mid-flight supportY is the ballistic height, and a restore there would float)
      st.lastGood = { cp: core.charPos.slice(), yaw: core.charYaw, sy: !core.jump && (!core.inter || core.inter === "release") ? core.supportY : st.lastGood?.sy ?? null }; }
    st.lastRootW = root.slice();   // (the strike pounce's pelvis offset)
    return st.lastOut = { ...(core.swPhase ? { swat: core.swPhase } : {}), rotations: rot, root, rootYaw: core.charYaw, arrived: arrived && (stateIdx === 0 || settled), tag_active: tag, contacts: st.cur.contacts, clip: clipName,
      ...(core.strike ? { strike_squared: core.squared ?? null, strike_dbg: core.action === "bat_sit" && core.strikeDbg ? { ...core.strikeDbg, hit: core.strikeDbg.hit.map((v, i) => +(v * st.s + (i === 1 ? 0 : st.origin[i])).toFixed(3)), p: core.strikeDbg.p.map((v, i) => +(v * st.s + (i === 1 ? 0 : st.origin[i])).toFixed(3)), toy: core.strikeDbg.toy.map((v, i) => +(v * st.s + (i === 1 ? 0 : st.origin[i])).toFixed(3)) } : null } : {}) };
  };
  ctl.debugState = () => st;   // (tools: brain_loop SKCAUSE)
  return ctl;
}
