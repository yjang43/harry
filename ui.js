// harry light: the interactive page's UI (tim 2026-12-24, jason; loaded by main.js only under &interact=1). v3 (user 12-24): a clean UI after
// Apple's design principles: clarity, deference to the content, depth.
//   - the cat and the room fill the screen edge to edge (the canvas covers the viewport, cropped at the sides / top, never letterboxed)
//   - two controls only, in one floating translucent "material" capsule at the bottom (backdrop blur, light / dark aware, safe-area aware,
//     44 pt targets, SF Symbols-style line icons + short labels): Toy (toggle) and Re-centre. No view buttons, no zoom, no mute, no debug text
//     (main.js's #b and #t are hidden under interact; pinch still zooms)
//   - a small quiet one-time tooltip ("Stroke to pet · Hold to pick up · Tap the floor to call") that fades; ?hint=1 always shows it
//   - subtle spring / ease transitions, off under prefers-reduced-motion
//   - NO sound (user 12-24 ~03:15): sound.js is parked in light/sound/. The brain's purr state is exposed to tests only: window.__snd
// Controls go through jack's TC when it has them (TC.toy {on(), set(b)}, TC.recenter()), else through what exists today:
// window.__light.interact.setWand / wand() and main.js's "Follow Harry" button (hidden, clicked).
// ctx (jack's touch.js context): cv (the canvas), onMind (callbacks fed every mind message), optional toy / recenter / onToy.

const CSS = `
html,body{height:100%;margin:0;background:#000;overscroll-behavior:none;-webkit-user-select:none;user-select:none;-webkit-touch-callout:none;-webkit-tap-highlight-color:transparent}
body{position:fixed;inset:0;touch-action:none;font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
#w{position:fixed;inset:0;padding:0;display:block;overflow:hidden;background:#000}
#c{position:absolute;left:var(--cx,0px);top:var(--cy,0px);width:var(--cw,100vw)!important;height:var(--ch,100vh)!important;max-width:none}
#b,#t{display:none!important}
.cap{--mat:rgba(246,246,248,.72);--ink:#1d1d1f;--ink2:rgba(60,60,67,.6);--on:#ff9500;--onink:#fff;--edge:rgba(0,0,0,.08);
  position:fixed;left:50%;bottom:calc(12px + env(safe-area-inset-bottom));transform:translateX(-50%);display:flex;gap:4px;padding:5px;border-radius:999px;
  background:var(--mat);-webkit-backdrop-filter:blur(24px) saturate(180%);backdrop-filter:blur(24px) saturate(180%);
  box-shadow:0 8px 28px rgba(0,0,0,.18),0 1px 2px rgba(0,0,0,.10),inset 0 0 0 .5px var(--edge);z-index:5;
  transition:opacity .35s ease,transform .45s cubic-bezier(.34,1.4,.64,1)}
.cap.hide{opacity:0;transform:translateX(-50%) translateY(16px)}
.cap button{display:flex;align-items:center;gap:7px;min-height:44px;min-width:44px;padding:0 16px 0 13px;border:0;border-radius:999px;background:transparent;
  color:var(--ink);white-space:nowrap;font:500 15px/1 -apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif;letter-spacing:-.01em;cursor:pointer;touch-action:manipulation;
  transition:background-color .25s ease,color .25s ease,transform .3s cubic-bezier(.34,1.56,.64,1)}
.cap button:active{transform:scale(.94)}
.cap button:focus-visible{outline:2px solid var(--on);outline-offset:2px}
.cap button[aria-pressed=true]{background:var(--on);color:var(--onink)}
.cap svg{width:21px;height:21px;flex:none;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
.tip{--mat:rgba(246,246,248,.72);--ink:#1d1d1f;position:fixed;left:50%;bottom:calc(74px + env(safe-area-inset-bottom));transform:translateX(-50%);
  padding:8px 14px;border-radius:14px;background:var(--mat);-webkit-backdrop-filter:blur(24px) saturate(180%);backdrop-filter:blur(24px) saturate(180%);
  color:var(--ink);font:13px/1.3 -apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif;white-space:nowrap;max-width:calc(100vw - 32px);
  box-shadow:0 4px 16px rgba(0,0,0,.14);pointer-events:none;z-index:5;opacity:0;transition:opacity .6s ease,transform .6s cubic-bezier(.34,1.3,.64,1)}
.tip.on{opacity:1;transform:translateX(-50%) translateY(-4px)}
@media (prefers-color-scheme:dark){.cap,.tip{--mat:rgba(44,44,46,.62);--ink:#f5f5f7;--edge:rgba(255,255,255,.10);--on:#ff9f0a;--onink:#1d1d1f}}
@media (max-width:360px){.cap button{padding:0 12px 0 10px;font-size:14px}.tip{white-space:normal;text-align:center}}
@media (prefers-reduced-motion:reduce){.cap,.cap button,.tip{transition:none!important}.cap button:active{transform:none}}
`;
// SF Symbols-style line icons (24 x 24, stroked): a wand toy (stick + string + ball) and a viewfinder (re-centre)
const ICON = {
  toy: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 4.5 11 9"/><path d="M11 9c1.8 1.2 3 3.4 3.4 6"/><circle cx="15.2" cy="18" r="2.6"/></svg>',
  centre: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8.5V6a2 2 0 0 1 2-2h2.5M15.5 4H18a2 2 0 0 1 2 2v2.5M20 15.5V18a2 2 0 0 1-2 2h-2.5M8.5 20H6a2 2 0 0 1-2-2v-2.5"/><circle cx="12" cy="12" r="2.4"/></svg>',
};

export function init(ctx = {}) {
  const q = new URLSearchParams(location.search), $ = (i) => document.getElementById(i), L = () => window.__light?.interact;
  document.head.insertAdjacentHTML("beforeend", `<style id="ui-css">${CSS}</style>`);
  document.querySelector('meta[name=theme-color]')?.setAttribute("content", "#000000");

  // ---- the picture covers the screen (scale = max of the two ratios, centred); hit-tests map through getBoundingClientRect, so cropping is fine
  const cv = ctx.cv ?? $("c");
  const cover = () => { if (!cv) return; const vw = innerWidth, vh = innerHeight, aw = cv.width || 960, ah = cv.height || 540, s = Math.max(vw / aw, vh / ah), w = aw * s, h = ah * s, R = document.documentElement.style;
    R.setProperty("--cw", `${w}px`); R.setProperty("--ch", `${h}px`); R.setProperty("--cx", `${(vw - w) / 2}px`); R.setProperty("--cy", `${(vh - h) / 2}px`); };
  addEventListener("resize", cover); addEventListener("orientationchange", () => setTimeout(cover, 300)); visualViewport?.addEventListener("resize", cover); cover();
  if (cv) new ResizeObserver(cover).observe(cv); // the drawing size may change (jack's single view)

  // ---- controls: one material capsule, Toy (toggle) + Re-centre
  const cap = document.createElement("div"); cap.className = "cap hide"; cap.id = "ui-cap"; cap.setAttribute("role", "toolbar"); cap.setAttribute("aria-label", "Controls");
  const mk = (id, icon, label, aria) => { const b = document.createElement("button"); b.id = id; b.type = "button"; b.innerHTML = `${ICON[icon]}<span>${label}</span>`; b.setAttribute("aria-label", aria); cap.append(b); return b; };
  const toyB = mk("ui-toy", "toy", "Toy", "Toy on a string"), cenB = mk("ui-centre", "centre", "Re-centre", "Re-centre on Harry");
  const toyOn = () => (ctx.toy?.on ? !!ctx.toy.on() : !!L()?.wand?.());
  const setToy = (b) => { if (ctx.toy?.set) ctx.toy.set(b); else L()?.setWand?.(b); paint(); };
  const paint = () => toyB.setAttribute("aria-pressed", String(toyOn()));
  toyB.addEventListener("click", (e) => { e.stopPropagation(); setToy(!toyOn()); });
  cenB.addEventListener("click", (e) => { e.stopPropagation(); if (ctx.recenter) ctx.recenter(); else [...($("b")?.querySelectorAll("button") ?? [])].find((x) => /follow/i.test(x.textContent))?.click(); });
  for (const k of ["pointerdown", "pointermove", "pointerup"]) cap.addEventListener(k, (e) => e.stopPropagation()); // taps on the capsule never reach the cat / floor
  document.body.append(cap); paint();
  ctx.onToy?.push?.(paint); setInterval(paint, 500); // the toy can switch off by itself
  // the capsule appears once the cat is on screen (main.js un-hides #b then), with a small spring
  const show = () => requestAnimationFrame(() => cap.classList.remove("hide"));
  const bar = $("b"); if (!bar || !bar.hidden) show(); else new MutationObserver((_, o) => { if (!bar.hidden) { o.disconnect(); show(); } }).observe(bar, { attributes: true, attributeFilter: ["hidden"] });

  // ---- one-time tooltip, small and quiet
  let seen = false; try { seen = localStorage.getItem("harry_hint") === "1"; } catch {}
  let hint = null;
  if (!seen || q.get("hint") === "1") {
    hint = document.createElement("div"); hint.id = "hint"; hint.className = "tip"; hint.setAttribute("role", "note");
    hint.textContent = "Stroke to pet · Hold to pick up · Tap the floor to call";
    document.body.append(hint);
    const on = () => requestAnimationFrame(() => hint?.classList.add("on"));
    if (!bar || !bar.hidden) setTimeout(on, 600); else new MutationObserver((_, o) => { if (!bar.hidden) { o.disconnect(); setTimeout(on, 600); } }).observe(bar, { attributes: true, attributeFilter: ["hidden"] });
    const hide = () => { if (!hint || !hint.isConnected) return; hint.classList.remove("on"); try { localStorage.setItem("harry_hint", "1"); } catch {} const h = hint; setTimeout(() => h.remove(), 700); };
    cv?.addEventListener("pointerdown", () => setTimeout(hide, 1800), { passive: true, once: true });
    setTimeout(hide, 9000);
  }

  // ---- no pinch-zoom / double-tap zoom of the page itself (iOS ignores user-scalable=no; gesture* is Safari-only)
  for (const k of ["gesturestart", "gesturechange"]) document.addEventListener(k, (e) => e.preventDefault(), { passive: false });
  let lastEnd = 0;
  document.addEventListener("touchend", (e) => { const t = performance.now(); if (t - lastEnd < 300 && e.target === cv) e.preventDefault(); lastEnd = t; }, { passive: false });

  // ---- the brain's purr state per mind message (tests only: tommy's touch soak judges it; nothing is played)
  const st = { lastSnd: null, updates: 0 };
  ctx.onMind?.push((m) => { if (m.snd) { st.lastSnd = m.snd; st.updates++; } });

  window.__snd = st;
  return { state: st, hint: () => hint, cap };
}
