"""
dashboard_html.py -- Browser-side animated dashboard for Piston Lab.

Why this file exists: animating with Matplotlib means Python redraws a whole figure and sends
it to the browser as an image for every frame, which is slow and choppy. Here Python only hands
the finished simulation Result to the browser ONCE (as JSON); the browser then animates it
itself at full frame rate with a <canvas> and requestAnimationFrame. No physics lives here: it
only DISPLAYS a Result produced by thermo.simulate().

    html = render_html([("A", res)])              # one case
    html = render_html([("A", resA), ("B", resB)])  # comparison
    streamlit.components.v1.html(html, height=height_for(2), scrolling=False)
"""
import json
import numpy as np

CASE_COLORS = {"A": "#60a5fa", "B": "#fb923c"}
MAX_POINTS = 600


def height_for(n_cases):
    """Iframe height (px) that fits the dashboard for 1 or 2 cases."""
    return 990 if n_cases == 1 else 1550


def _pack(tag, res):
    n = len(res.t)
    idx = np.arange(n) if n <= MAX_POINTS else np.unique(np.linspace(0, n - 1, MAX_POINTS).astype(int))
    regs = sorted(set(res.regime))
    r = lambda a, d=6: [round(float(v), d) for v in np.asarray(a)[idx]]
    p = res.params
    return {
        "tag": tag, "color": CASE_COLORS.get(tag, "#60a5fa"),
        "t": r(res.t, 5), "P": r(res.P, 4), "T": r(res.T, 4), "V": r(res.V, 7), "x": r(res.x, 6),
        "U": r(res.U, 6), "Q": r(res.Q, 6), "W": r(res.W, 6), "qdot": r(res.Qdot, 5),
        "reg": [regs.index(res.regime[i]) for i in idx], "regNames": regs,
        "Uinit": round(float(res.U_init), 6),
        "maxErr": float(abs(res.energy_error).max()),
        "xmin": float(p.x_min), "xmax": float(p.x_max), "vmin": float(p.v_min), "vmax": float(p.v_max),
        "load": float(p.f_applied), "friction": float(p.f_friction),
        "kspring": float(p.k_spring), "xspring": float(p.x_spring),
        "kind": getattr(res, "kind", "heat"),
        "gas": getattr(p, "gas", "Air"), "mw": 8.314 / getattr(p, "R", 0.287),
        "tamb": float(getattr(p, "t_amb", 300.0)), "ins": float(getattr(p, "insulation", 1.0)),
        "leak": float(getattr(p, "leak", 0.0)),
        "psafe": float(getattr(p, "p_safe", 0.0)), "tsafe": float(getattr(p, "t_safe", 0.0)),
        "m": r(res.m_hist if getattr(res, "m_hist", None) is not None else np.full(n, res.mass), 8),
        "Qh": r(res.Q_heater if getattr(res, "Q_heater", None) is not None else res.Q),
        "Ql": r(res.Q_loss if getattr(res, "Q_loss", None) is not None else np.zeros(n)),
        "El": r(res.E_leak if getattr(res, "E_leak", None) is not None else np.zeros(n)),
        "events": [[round(float(e[0]), 4), e[1], e[2]] for e in getattr(res, "events", [])],
        "nlabel": ("isochoric" if not np.isfinite(getattr(res, "n_poly", float("nan"))) and
                   getattr(res, "kind", "heat") == "poly" else
                   ("n = %.2f" % res.n_poly if getattr(res, "kind", "heat") == "poly" else "")),
    }


def render_html(cases):
    data = {"cases": [_pack(tag, res) for tag, res in cases]}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", blob)


TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root { --bg1:#0b1220; --bg2:#131c31; --card:rgba(255,255,255,.045); --line:rgba(255,255,255,.09);
          --ink:#e6eaf2; --mute:#8d9ab3; --accent:#60a5fa; }
  * { box-sizing:border-box; }
  html,body { margin:0; padding:0; background:transparent; color:var(--ink);
              font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  .root { background:linear-gradient(160deg,var(--bg1),var(--bg2)); border:1px solid var(--line);
          border-radius:16px; padding:12px; }
  .bar { display:flex; align-items:center; gap:10px; margin-bottom:12px; flex-wrap:wrap; }
  button { font:inherit; font-size:13px; color:var(--ink); background:rgba(255,255,255,.08);
           border:1px solid var(--line); border-radius:10px; padding:7px 14px; cursor:pointer; }
  button:hover { background:rgba(255,255,255,.15); }
  button.primary { background:var(--accent); color:#06101f; border-color:transparent; font-weight:650; min-width:92px; }
  button.primary:hover { filter:brightness(1.1); }
  select { font:inherit; font-size:13px; color:var(--ink); background:#1b263d; border:1px solid var(--line);
           border-radius:10px; padding:6px 8px; }
  input[type=range] { flex:1; min-width:160px; accent-color:var(--accent); }
  .time { font-variant-numeric:tabular-nums; font-size:13px; color:var(--mute); min-width:112px; text-align:right; }
  .layout { display:grid; gap:12px; }
  .layout.single { grid-template-columns:minmax(300px,380px) 1fr; }
  .layout.multi { grid-template-columns:1fr; }
  .cases { display:grid; gap:12px; }
  .multi .cases { grid-template-columns:1fr 1fr; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:10px; }
  .head { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; gap:8px; }
  .chip { font-size:12px; font-weight:650; padding:3px 10px; border-radius:999px; color:#06101f; }
  .pill { font-size:11.5px; padding:3px 10px; border-radius:999px; border:1px solid currentColor;
          white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:70%; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-bottom:8px; }
  .stat { background:rgba(255,255,255,.05); border-radius:10px; padding:6px 9px; }
  .stat .k { font-size:10.5px; letter-spacing:.06em; text-transform:uppercase; color:var(--mute); }
  .stat .v { font-size:19px; font-weight:650; font-variant-numeric:tabular-nums; margin-top:1px; }
  .stat .u { font-size:11px; font-weight:400; color:var(--mute); margin-left:3px; }
  canvas { display:block; width:100%; border-radius:10px; }
  .charts { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .charts .card { padding:6px; }
  .multi .charts { margin-top:0; }
  .card { position:relative; }
  .alert { position:absolute; left:10px; right:10px; top:78px; z-index:5; display:none; padding:7px 10px;
           border-radius:10px; font-size:12px; line-height:1.35; color:#fee2e2; background:rgba(127,29,29,.88);
           border:1px solid #ef4444; box-shadow:0 4px 18px rgba(0,0,0,.45); }
  .gauge-row { display:flex; gap:8px; align-items:stretch; margin-bottom:8px; }
  .gauge-row canvas { flex:0 0 150px; width:150px; height:112px; }
  .mini { flex:1; display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .mini .stat { padding:4px 8px; } .mini .stat .v { font-size:15px; } .mini .stat .k { font-size:9.5px; }
  .hint { font-size:11px; color:var(--mute); margin:2px 4px 0; }
  .legend { display:flex; gap:14px; font-size:12px; color:var(--mute); margin:0 4px 4px; }
  .legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
</style></head>
<body>
<div class="root" id="root">
  <div class="bar">
    <button class="primary" id="play">Pause</button>
    <button id="reset">Reset</button>
    <button id="stepb" title="Step back (1 % of the run)">◀ Step</button>
    <button id="stepf" title="Step forward (1 % of the run)">Step ▶</button>
    <input type="range" id="scrub" min="0" max="1000" value="0">
    <span class="time" id="time">t = 0.00 s</span>
    <select id="speed" title="Playback speed">
      <option value="0.5">0.5x</option><option value="1" selected>1x</option>
      <option value="2">2x</option><option value="4">4x</option>
    </select>
  </div>
  <div class="layout" id="layout"></div>
</div>
<script>
"use strict";
const DATA = __DATA__;
const cases = DATA.cases;
const multi = cases.length > 1;
const Ttotal = Math.max(...cases.map(c => c.t[c.t.length - 1]), 1e-9);
const Dbase = Math.min(12, Math.max(5, Ttotal));   // seconds of real time for the whole run at 1x
const dpr = Math.max(1, window.devicePixelRatio || 1);
const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- helpers
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function fmt(v, d) { return Number(v).toFixed(d); }
function niceStep(raw) {
  const e = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / e;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * e;
}
function ticks(lo, hi, n) {
  const step = niceStep((hi - lo) / n), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(v);
  return { out, step };
}
function tickLabel(v, step) {
  const d = step >= 1 ? 0 : Math.min(6, Math.ceil(-Math.log10(step)));
  return v.toFixed(d);
}
function rangeOf(arrs) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrs) for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (hi - lo < 1e-12) { const m = Math.max(Math.abs(hi) * 0.05, 1e-3); lo -= m; hi += m; }
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}
function fit(cv) {
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  cv._w = w; cv._h = h; return g;
}
// temperature (K) -> colour, cold blue -> violet -> orange -> red
const STOPS = [[250,[59,130,246]],[400,[99,102,241]],[550,[168,85,247]],[700,[244,114,82]],[850,[251,146,60]],[1000,[239,68,68]]];
function tempRGB(T) {
  if (T <= STOPS[0][0]) return STOPS[0][1];
  for (let i = 1; i < STOPS.length; i++) if (T <= STOPS[i][0]) {
    const [t0, c0] = STOPS[i-1], [t1, c1] = STOPS[i], f = (T - t0) / (t1 - t0);
    return c0.map((v, k) => v + (c1[k] - v) * f);
  }
  return STOPS[STOPS.length - 1][1];
}
const rgba = (c, a) => `rgba(${c[0]|0},${c[1]|0},${c[2]|0},${a})`;
const REG_COLORS = { "Constant volume": "#fbbf24", "expanding": "#34d399", "compressing": "#60a5fa" };
function regColor(name) {
  if (name.startsWith("Constant volume")) return REG_COLORS["Constant volume"];
  if (name.includes("expanding")) return REG_COLORS.expanding;
  if (name.includes("compressing")) return REG_COLORS.compressing;
  if (name === "idle") return "#94a3b8";
  if (name.startsWith("Spring")) return "#f472b6";
  if (name.startsWith("Polytropic")) return "#a78bfa";
  return "#c4b5fd";
}

// ---------------------------------------------------------------- build the DOM
const layout = $("layout");
layout.className = "layout " + (multi ? "multi" : "single");
const casesEl = document.createElement("div"); casesEl.className = "cases";
const chartsEl = document.createElement("div"); chartsEl.className = "charts";
layout.appendChild(casesEl);
const chartWrap = document.createElement("div");
chartWrap.appendChild(chartsEl);
layout.appendChild(chartWrap);

cases.forEach((c, ci) => {
  const card = document.createElement("div"); card.className = "card";
  card.innerHTML = `
    <div class="head">
      <span class="chip" style="background:${c.color}">${multi ? "Case " + c.tag : "Piston-cylinder"}${c.gas && c.gas !== "Air" ? " · " + c.gas : ""}</span>
      <span class="pill" id="pill${ci}"></span>
    </div>
    <div class="stats">
      <div class="stat"><div class="k">Pressure</div><div class="v"><span id="sP${ci}"></span><span class="u">kPa</span></div></div>
      <div class="stat"><div class="k">Temperature</div><div class="v"><span id="sT${ci}"></span><span class="u">K</span></div></div>
      <div class="stat"><div class="k">Volume</div><div class="v"><span id="sV${ci}"></span><span class="u">m³</span></div></div>
    </div>
    <div class="gauge-row">
      <canvas id="gd${ci}"></canvas>
      <div class="mini">
        <div class="stat"><div class="k">Temp. in Celsius</div><div class="v"><span id="mC${ci}"></span><span class="u">°C</span></div></div>
        <div class="stat"><div class="k">Gas mass</div><div class="v"><span id="mM${ci}"></span><span class="u">g</span></div></div>
        <div class="stat"><div class="k">V / T</div><div class="v"><span id="mVT${ci}"></span><span class="u">L/K</span></div></div>
        <div class="stat"><div class="k">P V / (m T) = R</div><div class="v"><span id="mR${ci}"></span><span class="u" id="mRu${ci}"></span></div></div>
      </div>
    </div>
    <div class="alert" id="al${ci}"></div>
    <canvas id="pis${ci}" style="height:330px;cursor:grab;touch-action:none"></canvas>
    <div class="hint">Drag the piston up or down to scrub through the run.</div>
    <canvas id="en${ci}" style="height:112px;margin-top:6px"></canvas>
    <canvas id="fl${ci}" style="height:196px;margin-top:6px"></canvas>`;
  casesEl.appendChild(card);
  c.particles = Array.from({ length: 46 }, () => ({
    u: Math.random(), v: Math.random(), a: Math.random() * 6.283, s: 0.6 + Math.random() * 0.8 }));
  c.qref = Math.max(1e-9, ...c.qdot.map(Math.abs));
  c.lref = 1e-9;                                              // largest heat-loss rate (kW) in the run
  for (let i = 0; i + 1 < c.t.length; i++) { const d = c.t[i + 1] - c.t[i]; if (d > 1e-12) c.lref = Math.max(c.lref, Math.abs(c.Ql[i + 1] - c.Ql[i]) / d); }
  c.geo = null;
  c.rg = (() => { let m = 1e-9; for (let i = 0; i < c.t.length; i++)
      m = Math.max(m, Math.abs(c.Q[i]), Math.abs(c.W[i]), Math.abs(c.U[i] - c.Uinit)); return m; })();
  c.m0 = c.m[0];
});

const CHARTS = [
  { id: "P",  title: "Pressure [kPa]",    x: "t", y: "P", col: "#60a5fa" },
  { id: "T",  title: "Temperature [K]",   x: "t", y: "T", col: "#f87171" },
  { id: "V",  title: "Volume [m³]",       x: "t", y: "V", col: "#34d399" },
  { id: "PV", title: "P–V diagram",       x: "V", y: "P", col: "#e2e8f0" },
];
CHARTS.forEach(ch => {
  const card = document.createElement("div"); card.className = "card";
  card.innerHTML = `<canvas id="ch${ch.id}" style="height:${multi ? 250 : 390}px;cursor:${ch.x === "t" ? "ew-resize" : "default"}"></canvas>`;
  chartsEl.appendChild(card);
  ch.cv = card.firstChild;
  ch.xr = ch.x === "t" ? [0, Ttotal] : rangeOf(cases.map(c => c.V));
  ch.yr = rangeOf(cases.map(c => c[ch.y]));
});
if (multi) {
  const lg = document.createElement("div"); lg.className = "legend";
  lg.innerHTML = cases.map(c => `<span><i style="background:${c.color}"></i>Case ${c.tag}</span>`).join("");
  chartWrap.insertBefore(lg, chartsEl);
}

// ---------------------------------------------------------------- state + interpolation
let p = 0, playing = true, speed = 1, last = null, dirty = true;
function locate(c, t) {
  const a = c.t; let lo = 0, hi = a.length - 1;
  if (t >= a[hi]) return { i: hi - 1, f: 1 };
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (a[m] <= t) lo = m; else hi = m; }
  const d = a[lo + 1] - a[lo];
  return { i: lo, f: d > 1e-12 ? (t - a[lo]) / d : 0 };
}
function at(c, key, loc) { const a = c[key]; return a[loc.i] + (a[loc.i + 1] - a[loc.i]) * loc.f; }
function state(c, t) {
  const tt = Math.min(t, c.t[c.t.length - 1]), loc = locate(c, tt), s = { loc, t: tt };
  for (const k of ["P","T","V","x","U","Q","W","qdot","m","Qh","Ql","El"]) s[k] = at(c, k, loc);
  const dd = c.t[loc.i + 1] - c.t[loc.i];
  s.lossRate = dd > 1e-12 ? (c.Ql[loc.i + 1] - c.Ql[loc.i]) / dd : 0;
  s.leakRate = dd > 1e-12 ? (c.m[loc.i] - c.m[loc.i + 1]) / dd / c.m0 : 0;
  s.reg = c.regNames[c.reg[loc.f > 0.999 ? Math.min(loc.i + 1, c.reg.length - 1) : loc.i]];
  return s;
}

// ---------------------------------------------------------------- piston canvas
function drawPiston(c, ci, s, dt, now) {
  const cv = $("pis" + ci), g = cv._g; const w = cv._w, h = cv._h;
  g.clearRect(0, 0, w, h);
  const cx = w * 0.40, iw = Math.min(w * 0.46, 190), L = cx - iw / 2, R = cx + iw / 2;
  const cylTop = h * 0.24, base = h * 0.76, ch = base - cylTop;
  const scale = ch / (c.xmax * 1.04);
  const yOf = x => base - x * scale;
  const pth = 14, pistonY = yOf(s.x) - pth;
  const col = tempRGB(s.T);
  c.geo = { base, scale, pistonY, pth, cx, iw };
  const failedNow = c.events.length > 0 && s.t >= c.events[0][0] - 1e-9;

  // insulation jacket (thicker = better insulated) around the cylinder
  if (c.ins > 0.02) {
    const jt = 3 + 9 * c.ins;
    g.fillStyle = "rgba(214,185,140,.55)";
    g.fillRect(L - 2.5 - jt, cylTop - 8, jt, base - cylTop + 10); g.fillRect(R + 2.5, cylTop - 8, jt, base - cylTop + 10);
    g.fillRect(L - 2.5 - jt, base + 2.5, iw + 5 + 2 * jt, jt * 0.7);
  }

  // soft floor shadow
  const sh = g.createRadialGradient(cx, base + 6, 4, cx, base + 6, iw * 0.9);
  sh.addColorStop(0, "rgba(0,0,0,.35)"); sh.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = sh; g.fillRect(0, base - 4, w, 30);

  // gas body with glow
  const gasTop = pistonY + pth;
  g.save();
  g.shadowColor = rgba(col, .75); g.shadowBlur = 26;
  const gg = g.createLinearGradient(0, gasTop, 0, base);
  gg.addColorStop(0, rgba(col, .55)); gg.addColorStop(1, rgba(col, .92));
  g.fillStyle = gg; g.fillRect(L + 2, gasTop, iw - 4, Math.max(0, base - gasTop));
  g.restore();

  // molecules: speed grows with sqrt(T)
  const bw = iw - 4, bh = Math.max(4, base - gasTop), vscale = Math.sqrt(s.T / 300 * 28.97 / c.mw);
  const nShow = Math.max(3, Math.round(c.particles.length * s.m / c.m0));
  g.save(); g.beginPath(); g.rect(L + 2, gasTop, bw, bh); g.clip();
  for (let qi = 0; qi < nShow; qi++) {
    const q = c.particles[qi];
    q.a += (Math.random() - 0.5) * 2.2 * dt;
    q.u += Math.cos(q.a) * q.s * 62 * vscale * dt / bw;
    q.v += Math.sin(q.a) * q.s * 62 * vscale * dt / bh;
    if (q.u < 0 || q.u > 1) { q.u = clamp(q.u, 0, 1); q.a = Math.PI - q.a; }
    if (q.v < 0 || q.v > 1) { q.v = clamp(q.v, 0, 1); q.a = -q.a; }
    const px = L + 2 + q.u * bw, py = gasTop + q.v * bh;
    g.fillStyle = "rgba(255,255,255,.88)"; g.shadowColor = "rgba(255,255,255,.9)"; g.shadowBlur = 6;
    g.beginPath(); g.arc(px, py, 2.1, 0, 6.283); g.fill();
  }
  g.restore();

  // walls (open top) and base plate
  g.lineCap = "round"; g.lineJoin = "round";
  g.strokeStyle = "#9fb0cc"; g.lineWidth = 5;
  g.beginPath(); g.moveTo(L, cylTop - 8); g.lineTo(L, base); g.lineTo(R, base); g.lineTo(R, cylTop - 8); g.stroke();
  g.strokeStyle = "rgba(255,255,255,.35)"; g.lineWidth = 1.2;
  g.beginPath(); g.moveTo(L + 2.5, cylTop - 6); g.lineTo(L + 2.5, base - 2); g.stroke();

  // mechanical stops
  g.fillStyle = "#fbbf24"; g.font = "10.5px system-ui"; g.textBaseline = "middle";
  for (const [xs, name] of [[c.xmin, "lower stop"], [c.xmax, "upper stop"]]) {
    const y = yOf(xs);
    g.fillRect(L - 1, y - 1.5, 13, 3); g.fillRect(R - 12, y - 1.5, 13, 3);
    g.fillStyle = "rgba(251,191,36,.9)"; g.textAlign = "left"; g.fillText(name, R + 10, y);
    g.fillStyle = "#fbbf24";
  }

  // piston head (brushed steel)
  const pg = g.createLinearGradient(0, pistonY, 0, pistonY + pth);
  pg.addColorStop(0, "#cbd5e1"); pg.addColorStop(0.5, "#8b9bb4"); pg.addColorStop(1, "#4b5a74");
  g.fillStyle = pg; g.beginPath(); g.roundRect(L + 3, pistonY, iw - 6, pth, 4); g.fill();
  g.strokeStyle = "rgba(255,255,255,.4)"; g.lineWidth = 1; g.stroke();

  // weights on top of piston: one block per 2500 N (max 8)
  const nW = c.kspring > 0 || c.kind === "poly" ? 0 : Math.min(8, Math.round(c.load / 2500)), bwid = iw * 0.62, bhgt = 7;
  for (let k = 0; k < nW; k++) {
    const y = pistonY - (k + 1) * (bhgt + 1);
    const wg = g.createLinearGradient(0, y, 0, y + bhgt);
    wg.addColorStop(0, "#64748b"); wg.addColorStop(1, "#334155");
    g.fillStyle = wg; g.beginPath(); g.roundRect(cx - bwid / 2, y, bwid, bhgt, 2); g.fill();
  }
  g.fillStyle = "#cbd5e1"; g.font = "11.5px system-ui"; g.textAlign = "center"; g.textBaseline = "alphabetic";
  const labY = Math.max(12, pistonY - Math.max(nW, 1) * (bhgt + 1) - 6);
  if (c.kind === "poly") { g.fillStyle = "#c4b5fd"; g.fillText(`polytropic process, ${c.nlabel}`, cx, labY); }
  else if (c.kspring <= 0) g.fillText(`load ${Math.round(c.load).toLocaleString()} N`, cx, labY);
  if (c.kspring > 0) {   // coil spring anchored above the piston; engages at x_spring
    const free = Math.max(0.30 * c.xmax, 1.7 * (c.xmax - c.xspring)), anchorY = Math.max(16, yOf(Math.min(c.xspring + free, 1.45 * c.xmax)));
    const endY = Math.min(pistonY, yOf(c.xspring));       // lower end of the spring
    const top = anchorY, bot = Math.max(top + 8, endY), n = 11, amp = iw * 0.17;
    g.strokeStyle = "#f472b6"; g.lineWidth = 2.4; g.beginPath(); g.moveTo(cx, top);
    for (let i = 0; i < n; i++) { const yy = top + (bot - top) * (i + 0.5) / n; g.lineTo(cx + (i % 2 ? amp : -amp), yy); }
    g.lineTo(cx, bot); g.stroke();
    g.fillStyle = "#94a3b8"; g.fillRect(cx - iw * 0.3, top - 5, iw * 0.6, 5);   // ceiling plate
    if (bot < pistonY - 1) { g.strokeStyle = "rgba(244,114,182,.5)"; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(cx, bot); g.lineTo(cx, pistonY); g.stroke(); g.setLineDash([]); }
    g.fillStyle = "#f9a8d4"; g.font = "11px system-ui"; g.textAlign = "left";
    g.fillText(`spring k = ${Math.round(c.kspring).toLocaleString()} N/m`, R + 10, Math.max(14, top + 8));
    g.textAlign = "center";
    g.fillStyle = "#cbd5e1"; g.font = "11.5px system-ui";
    if (c.load > 0) g.fillText(`load ${Math.round(c.load).toLocaleString()} N`, cx, Math.min(h - 6, pistonY + pth + 14));
  }
  if (c.friction > 0) { g.fillStyle = "#94a3b8"; g.fillText(`friction ${Math.round(c.friction).toLocaleString()} N`, cx, labY - 13 < 10 ? h - 6 : labY - 13); }

  // leak: gas puffs escaping through a port in the wall
  if (c.leak > 0) {
    const leaking = s.leakRate > 1e-6;
    g.fillStyle = "#a78bfa"; g.fillRect(R - 1, gasTop + 8, 7, 6);
    if (leaking) for (let k = 0; k < 5; k++) {
      const ph = ((now / 520) + k / 5) % 1;
      g.fillStyle = `rgba(196,181,253,${0.9 * (1 - ph)})`;
      g.beginPath(); g.arc(R + 10 + ph * 34, gasTop + 11 - ph * 9 + Math.sin(now / 90 + k) * 1.5, 2.4 + ph * 2.2, 0, 6.283); g.fill();
    }
    g.fillStyle = "#c4b5fd"; g.font = "10.5px system-ui"; g.textAlign = "left";
    g.fillText(`leak ${(100 * s.leakRate).toFixed(1)} %/s`, R + 12, gasTop + 32);
  }
  // heat lost through the walls: orange arrows pointing away from the cylinder
  if (s.lossRate > 1e-9) {
    const k = clamp(s.lossRate / c.lref, 0.15, 1), len = 10 + 22 * k;
    g.strokeStyle = "rgba(251,146,60,.95)"; g.fillStyle = "rgba(251,146,60,.95)"; g.lineWidth = 2;
    const jt = 3 + 9 * c.ins;
    for (const side of [-1, 1]) for (let j = 0; j < 3; j++) {
      const y = gasTop + (base - gasTop) * (0.2 + 0.3 * j), x0 = side < 0 ? L - 6 - jt : R + 6 + jt, ph = ((now / 700) + j / 3) % 1;
      const xa = x0 + side * ph * 8, xb = xa + side * len;
      g.globalAlpha = 1 - 0.6 * ph;
      g.beginPath(); g.moveTo(xa, y); g.lineTo(xb, y); g.stroke();
      g.beginPath(); g.moveTo(xb, y); g.lineTo(xb - side * 6, y - 4); g.lineTo(xb - side * 6, y + 4); g.closePath(); g.fill();
      g.globalAlpha = 1;
    }
    g.fillStyle = "#fdba74"; g.font = "10.5px system-ui"; g.textAlign = "left";
    g.fillText(`heat lost ${fmt(s.lossRate, 2)} kW`, 4, 14);
  }
  if (c.ins < 0.999 || c.tamb !== 300) { g.fillStyle = "#94a3b8"; g.font = "10.5px system-ui"; g.textAlign = "left";
    g.fillText(`insulation ${Math.round(c.ins * 100)} %  |  ambient ${Math.round(c.tamb)} K`, 4, h - 16); }
  if (failedNow) {                                         // red flash: a safety limit was exceeded
    const fl = 0.35 + 0.25 * Math.sin(now / 110);
    g.strokeStyle = `rgba(239,68,68,${fl + 0.35})`; g.lineWidth = 4; g.strokeRect(2, 2, w - 4, h - 4);
  }

  // heat source: flames (heating) or snowflakes (cooling)
  const q = s.qdot, inten = clamp(Math.abs(q) / c.qref, 0, 1);
  if (Math.abs(q) > 1e-9) {
    const tt = now / 1000, n = 6, span = iw * 0.9;
    for (let k = 0; k < n; k++) {
      const fx = cx - span / 2 + (k + 0.5) * span / n;
      if (q > 0) {
        const fh = (16 + 22 * inten) * (0.75 + 0.25 * Math.sin(tt * 9 + k * 1.9)) + 6;
        const fw = span / n * 0.42;
        const fg = g.createLinearGradient(0, base + 8, 0, base + 8 + fh);
        fg.addColorStop(0, "rgba(253,224,71,.95)"); fg.addColorStop(0.55, "rgba(251,146,60,.9)"); fg.addColorStop(1, "rgba(239,68,68,0)");
        g.fillStyle = fg; g.shadowColor = "rgba(251,146,60,.8)"; g.shadowBlur = 12;
        g.beginPath(); g.moveTo(fx - fw, base + 8);
        g.quadraticCurveTo(fx - fw * 0.2, base + 8 + fh * 0.5, fx + Math.sin(tt * 7 + k) * 4, base + 8 + fh);
        g.quadraticCurveTo(fx + fw * 0.2, base + 8 + fh * 0.5, fx + fw, base + 8);
        g.closePath(); g.fill(); g.shadowBlur = 0;
      } else {
        const fy = base + 16 + ((tt * 22 + k * 11) % 26), r = 5 + 3 * inten;
        g.strokeStyle = `rgba(147,197,253,${0.9 - (fy - base - 16) / 40})`; g.lineWidth = 1.6;
        g.shadowColor = "rgba(147,197,253,.9)"; g.shadowBlur = 8;
        for (let a = 0; a < 3; a++) {
          const an = a * Math.PI / 3 + tt * 0.6 + k;
          g.beginPath(); g.moveTo(fx - Math.cos(an) * r, fy - Math.sin(an) * r);
          g.lineTo(fx + Math.cos(an) * r, fy + Math.sin(an) * r); g.stroke();
        }
        g.shadowBlur = 0;
      }
    }
    g.fillStyle = q > 0 ? "#fdba74" : "#93c5fd"; g.font = "600 12px system-ui"; g.textAlign = "center";
    g.fillText(`${q > 0 ? "heating" : "cooling"} ${fmt(Math.abs(q), 2)} kW`, cx, h - 4);
  }
}

// ---------------------------------------------------------------- energy bars
function drawEnergy(c, ci, s) {
  const cv = $("en" + ci), g = cv._g, w = cv._w, h = cv._h;
  g.clearRect(0, 0, w, h);
  const rows = [["Q in", s.Q, "#f87171"], ["W out", s.W, "#34d399"], ["ΔU", s.U - c.Uinit, "#60a5fa"]];
  const x0 = 46, x1 = w - 58, zero = (x0 + x1) / 2, half = (x1 - x0) / 2, m = c.rg * 1.05;
  g.font = "11.5px system-ui"; g.textBaseline = "middle";
  rows.forEach(([name, v, color], k) => {
    const y = 12 + k * 25, len = clamp(v / m, -1, 1) * half;
    g.fillStyle = "rgba(255,255,255,.05)"; g.beginPath(); g.roundRect(x0, y, x1 - x0, 15, 6); g.fill();
    g.fillStyle = color; g.shadowColor = color; g.shadowBlur = 8;
    g.beginPath(); g.roundRect(Math.min(zero, zero + len), y, Math.max(2, Math.abs(len)), 15, 6); g.fill(); g.shadowBlur = 0;
    g.fillStyle = "#cbd5e1"; g.textAlign = "left"; g.fillText(name, 2, y + 8);
    g.textAlign = "right"; g.fillText(fmt(v, 2), w - 4, y + 8);
  });
  g.strokeStyle = "rgba(255,255,255,.35)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(zero, 8); g.lineTo(zero, 12 + 3 * 25 - 6); g.stroke();
  g.fillStyle = "#8d9ab3"; g.textAlign = "left"; g.font = "11px system-ui";
  g.fillText(`kJ  |  Q − W${c.leak > 0 ? " − E_leak" : ""} − ΔU closes to ${c.maxErr.toExponential(1)} kJ`, 2, h - 8);
}

// ---------------------------------------------------------------- pressure dial gauge
function niceCeil(v) { const e = Math.pow(10, Math.floor(Math.log10(v))), f = v / e; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * e; }
function drawGauge(c, ci, s) {
  const cv = $("gd" + ci), g = cv._g, w = cv._w, h = cv._h;
  g.clearRect(0, 0, w, h);
  const pmax = Math.max(...c.P), top = niceCeil(Math.max(pmax * 1.1, c.psafe > 0 ? Math.min(c.psafe * 1.05, 3 * pmax) : 0));
  const cx = w / 2, cy = h * 0.62, r = Math.min(w / 2 - 6, h * 0.58), a0 = Math.PI * 0.8, a1 = Math.PI * 2.2;   // 252-degree sweep
  const ang = v => a0 + (a1 - a0) * clamp(v / top, 0, 1);
  g.lineCap = "butt";
  g.lineWidth = 8; g.strokeStyle = "rgba(255,255,255,.10)"; g.beginPath(); g.arc(cx, cy, r, a0, a1); g.stroke();
  const frac = s.P / top, col = c.psafe > 0 && s.P > c.psafe ? "#ef4444" : "#60a5fa";
  g.strokeStyle = col; g.beginPath(); g.arc(cx, cy, r, a0, ang(s.P)); g.stroke();
  if (c.psafe > 0 && c.psafe < top) { g.strokeStyle = "rgba(239,68,68,.9)"; g.lineWidth = 3; g.beginPath(); g.arc(cx, cy, r + 7, ang(c.psafe), a1); g.stroke(); }
  g.font = "9.5px system-ui"; g.fillStyle = "#8d9ab3"; g.textAlign = "center"; g.textBaseline = "middle";
  const nt = 5;
  for (let k = 0; k <= nt; k++) {
    const a = a0 + (a1 - a0) * k / nt, x1 = cx + Math.cos(a) * (r - 6), y1 = cy + Math.sin(a) * (r - 6), x2 = cx + Math.cos(a) * (r - 12), y2 = cy + Math.sin(a) * (r - 12);
    g.strokeStyle = "rgba(255,255,255,.35)"; g.lineWidth = 1; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    g.fillText(String(Math.round(top * k / nt)), cx + Math.cos(a) * (r - 21), cy + Math.sin(a) * (r - 21));
  }
  const a = ang(s.P);                                                   // needle
  g.strokeStyle = "#fb923c"; g.lineWidth = 2.4; g.lineCap = "round";
  g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(a) * (r - 9), cy + Math.sin(a) * (r - 9)); g.stroke();
  g.fillStyle = "#fb923c"; g.beginPath(); g.arc(cx, cy, 4, 0, 6.283); g.fill();
  g.fillStyle = "#e6eaf2"; g.font = "600 12px system-ui"; g.textAlign = "center"; g.textBaseline = "alphabetic";
  g.fillText(fmt(s.P, 1) + " kPa", cx, cy + r * 0.62);
  g.fillStyle = "#8d9ab3"; g.font = "9.5px system-ui"; g.fillText("absolute", cx, cy + r * 0.62 + 10);
}

// ---------------------------------------------------------------- energy-flow (Sankey) diagram
function drawFlow(c, ci, s) {
  const cv = $("fl" + ci), g = cv._g, w = cv._w, h = cv._h;
  g.clearRect(0, 0, w, h);
  const dU = s.U - c.Uinit;
  const items = [   // [name if the value enters the gas, name if it leaves, signed value entering, colour]
    ["Heat in (heater)", "Heat removed (cooling)", s.Qh, "#f87171"],
    ["Heat gained from ambient", "Lost to ambient", -s.Ql, "#fb923c"],
    ["Work done ON gas", "Work done BY gas", -s.W, "#34d399"],
    ["Internal energy released", "Internal energy stored", -dU, "#60a5fa"],
    ["", "Carried out by leaked gas", -s.El, "#a78bfa"]];
  const src = [], snk = [];
  for (const [pn, nn, v, col] of items) { if (v > 1e-7) src.push({ n: pn, v, col }); else if (v < -1e-7) snk.push({ n: nn, v: -v, col }); }
  g.font = "600 12px system-ui"; g.fillStyle = "#e6eaf2"; g.textAlign = "left"; g.textBaseline = "alphabetic";
  g.fillText("Energy flow so far [kJ]", 2, 13);
  const tot = Math.max(src.reduce((a, b) => a + b.v, 0), snk.reduce((a, b) => a + b.v, 0));
  if (tot < 1e-6 || !src.length || !snk.length) {
    g.fillStyle = "#8d9ab3"; g.font = "11.5px system-ui"; g.fillText("No energy has flowed yet. Press play.", 2, h / 2); return; }
  const top = 24, bot = h - 6, gap = 7, n = Math.max(src.length, snk.length);
  const sc = (bot - top - (n - 1) * gap) / tot;
  const xL = Math.min(125, w * 0.30), xR = w - Math.min(168, w * 0.43), nw = 11;
  let y = top; src.forEach(o => { o.y0 = y; o.h = o.v * sc; y += o.h + gap; o.cur = o.y0; });
  y = top; snk.forEach(o => { o.y0 = y; o.h = o.v * sc; y += o.h + gap; o.cur = o.y0; });
  const sumS = src.reduce((a, b) => a + b.v, 0), sumK = snk.reduce((a, b) => a + b.v, 0);
  for (const a of src) for (const b of snk) {
    const fh = a.h * (b.v / sumK), fh2 = b.h * (a.v / sumS);          // ribbon thickness at each end
    const ya = a.cur, yb = b.cur; a.cur += fh; b.cur += fh2;
    const x1 = xL + nw, x2 = xR, mx = (x1 + x2) / 2;
    const rg = g.createLinearGradient(x1, 0, x2, 0);
    rg.addColorStop(0, a.col + "99"); rg.addColorStop(1, b.col + "99");
    g.fillStyle = rg; g.beginPath(); g.moveTo(x1, ya);
    g.bezierCurveTo(mx, ya, mx, yb, x2, yb); g.lineTo(x2, yb + fh2);
    g.bezierCurveTo(mx, yb + fh2, mx, ya + fh, x1, ya + fh); g.closePath(); g.fill();
  }
  g.font = "10.5px system-ui";
  for (const a of src) {
    g.fillStyle = a.col; g.fillRect(xL, a.y0, nw, Math.max(2, a.h));
    g.fillStyle = "#cbd5e1"; g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText(a.n, xL - 5, a.y0 + Math.max(2, a.h) / 2 - 6); g.fillStyle = "#fff"; g.font = "600 11px system-ui";
    g.fillText(fmt(a.v, 2), xL - 5, a.y0 + Math.max(2, a.h) / 2 + 6); g.font = "10.5px system-ui";
  }
  for (const b of snk) {
    g.fillStyle = b.col; g.fillRect(xR, b.y0, nw, Math.max(2, b.h));
    g.fillStyle = "#cbd5e1"; g.textAlign = "left"; g.textBaseline = "middle";
    g.fillText(b.n, xR + nw + 5, b.y0 + Math.max(2, b.h) / 2 - 6); g.fillStyle = "#fff"; g.font = "600 11px system-ui";
    g.fillText(fmt(b.v, 2), xR + nw + 5, b.y0 + Math.max(2, b.h) / 2 + 6); g.font = "10.5px system-ui";
  }
  g.textBaseline = "alphabetic";
}

// ---------------------------------------------------------------- line charts
const PAD = { l: 50, r: 12, t: 26, b: 26 };
function drawChart(ch, states, tNow) {
  const cv = ch.cv, g = cv._g, w = cv._w, h = cv._h;
  g.clearRect(0, 0, w, h);
  const pw = w - PAD.l - PAD.r, ph = h - PAD.t - PAD.b;
  const X = v => PAD.l + (v - ch.xr[0]) / (ch.xr[1] - ch.xr[0]) * pw;
  const Y = v => PAD.t + (1 - (v - ch.yr[0]) / (ch.yr[1] - ch.yr[0])) * ph;
  g.font = "10.5px system-ui"; g.fillStyle = "#8d9ab3"; g.strokeStyle = "rgba(255,255,255,.07)"; g.lineWidth = 1;
  const ty = ticks(ch.yr[0], ch.yr[1], 4), tx = ticks(ch.xr[0], ch.xr[1], 5);
  g.textAlign = "right"; g.textBaseline = "middle";
  for (const v of ty.out) { const y = Math.round(Y(v)) + 0.5; g.beginPath(); g.moveTo(PAD.l, y); g.lineTo(w - PAD.r, y); g.stroke(); g.fillText(tickLabel(v, ty.step), PAD.l - 6, y); }
  g.textAlign = "center"; g.textBaseline = "top";
  for (const v of tx.out) { const x = Math.round(X(v)) + 0.5; g.beginPath(); g.moveTo(x, PAD.t); g.lineTo(x, PAD.t + ph); g.stroke(); g.fillText(tickLabel(v, tx.step), x, PAD.t + ph + 5); }
  g.fillStyle = "#e6eaf2"; g.font = "600 12px system-ui"; g.textAlign = "left"; g.textBaseline = "alphabetic";
  g.fillText(ch.title, PAD.l, 15);
  if (ch.x === "V") { g.fillStyle = "#8d9ab3"; g.font = "10.5px system-ui"; g.textAlign = "right"; g.fillText("V [m³]", w - PAD.r, 15); }
  else { g.fillStyle = "#8d9ab3"; g.font = "10.5px system-ui"; g.textAlign = "right"; g.fillText("time [s]", w - PAD.r, 15); }

  // P-V: dashed volume limits
  if (ch.x === "V") {
    g.setLineDash([4, 4]); g.strokeStyle = "rgba(251,191,36,.45)";
    for (const v of [cases[0].vmin, cases[0].vmax]) if (v > ch.xr[0] && v < ch.xr[1]) {
      g.beginPath(); g.moveTo(X(v), PAD.t); g.lineTo(X(v), PAD.t + ph); g.stroke(); }
    g.setLineDash([]);
  }

  if (ch.y === "P" || ch.y === "T") {                         // cylinder safety limits
    const lim = Math.max(...cases.map(c => ch.y === "P" ? c.psafe : c.tsafe));
    if (lim > 0 && lim > ch.yr[0] && lim < ch.yr[1]) {
      g.setLineDash([6, 4]); g.strokeStyle = "rgba(239,68,68,.85)"; g.lineWidth = 1.4;
      g.beginPath(); g.moveTo(PAD.l, Y(lim)); g.lineTo(w - PAD.r, Y(lim)); g.stroke(); g.setLineDash([]);
      g.fillStyle = "rgba(252,165,165,.95)"; g.font = "10.5px system-ui"; g.textAlign = "right"; g.textBaseline = "bottom";
      g.fillText("safety limit " + Math.round(lim), w - PAD.r - 2, Y(lim) - 2);
    }
  }
  cases.forEach((c, ci) => {
    const color = multi ? c.color : ch.col, s = states[ci], xs = c[ch.x], ys = c[ch.y];
    // faint full run
    g.strokeStyle = rgba(hexRGB(color), 0.22); g.lineWidth = 1.6; g.beginPath();
    xs.forEach((xv, i) => { i ? g.lineTo(X(xv), Y(ys[i])) : g.moveTo(X(xv), Y(ys[i])); }); g.stroke();
    // history up to now
    const pts = [];
    for (let i = 0; i <= s.loc.i; i++) pts.push([xs[i], ys[i]]);
    const nowPt = [s[ch.x === "t" ? "t" : "V"], s[ch.y]]; pts.push(nowPt);
    if (ch.x === "t" && !multi && pts.length > 1) {                 // soft area fill under the curve
      const ag = g.createLinearGradient(0, PAD.t, 0, PAD.t + ph);
      ag.addColorStop(0, rgba(hexRGB(color), 0.28)); ag.addColorStop(1, rgba(hexRGB(color), 0));
      g.fillStyle = ag; g.beginPath(); g.moveTo(X(pts[0][0]), PAD.t + ph);
      pts.forEach(pt => g.lineTo(X(pt[0]), Y(pt[1])));
      g.lineTo(X(nowPt[0]), PAD.t + ph); g.closePath(); g.fill();
    }
    g.save(); g.shadowColor = color; g.shadowBlur = 9; g.strokeStyle = color; g.lineWidth = 2.4; g.lineJoin = "round";
    g.beginPath(); pts.forEach((pt, i) => { i ? g.lineTo(X(pt[0]), Y(pt[1])) : g.moveTo(X(pt[0]), Y(pt[1])); }); g.stroke(); g.restore();
    // current point
    g.fillStyle = color; g.shadowColor = color; g.shadowBlur = 12;
    g.beginPath(); g.arc(X(nowPt[0]), Y(nowPt[1]), 4.5, 0, 6.283); g.fill(); g.shadowBlur = 0;
    g.strokeStyle = "#0b1220"; g.lineWidth = 1.5; g.stroke();
  });
  if (ch.x === "V" && !multi) {                                       // labelled states on the P-V diagram
    const c = cases[0], s = states[0];
    g.font = "600 11px system-ui"; g.textAlign = "left"; g.textBaseline = "bottom";
    g.fillStyle = "#fbbf24"; g.beginPath(); g.arc(X(c.V[0]), Y(c.P[0]), 3.5, 0, 6.283); g.fill();
    g.fillText("1 start", X(c.V[0]) + 7, Y(c.P[0]) - 5);
    if (s.t > 1e-9) { g.fillStyle = "#e2e8f0"; g.fillText(`2 now (${fmt(s.V, 4)} m³, ${fmt(s.P, 0)} kPa)`, Math.min(X(s.V) + 7, w - PAD.r - 150), Y(s.P) - 8); }
  }
  if (ch.x === "t") {                                                 // playhead
    g.strokeStyle = "rgba(255,255,255,.28)"; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(X(tNow), PAD.t); g.lineTo(X(tNow), PAD.t + ph); g.stroke(); g.setLineDash([]);
  }
}
function hexRGB(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }

// ---------------------------------------------------------------- frame loop
function updateStats(ci, s) {
  $("sP" + ci).textContent = fmt(s.P, 1);
  $("sT" + ci).textContent = fmt(s.T, 1);
  $("sV" + ci).textContent = fmt(s.V, 4);
  const cc = cases[ci], Rg = 8.314 / cc.mw;
  $("mC" + ci).textContent = fmt(s.T - 273.15, 1);
  $("mM" + ci).textContent = fmt(s.m * 1000, 2);
  $("mVT" + ci).textContent = fmt(s.V * 1000 / s.T, 4);
  const Rn = s.P * s.V / (s.m * s.T);
  $("mR" + ci).textContent = fmt(Rn, 4);
  $("mRu" + ci).textContent = Math.abs(Rn / Rg - 1) < 1e-4 ? "✓" : "";
  const pill = $("pill" + ci);
  pill.textContent = s.reg; pill.style.color = regColor(s.reg);
  const ev = cases[ci].events.filter(e => s.t >= e[0] - 1e-9), al = $("al" + ci);
  if (ev.length) { al.style.display = "block"; al.textContent = "⚠ " + ev[0][2]; } else al.style.display = "none";
}
function render(now, dt) {
  const tNow = p * Ttotal;
  const states = cases.map(c => state(c, tNow));
  cases.forEach((c, ci) => {
    drawPiston(c, ci, states[ci], dt, now);
    if (dirty) { drawEnergy(c, ci, states[ci]); drawFlow(c, ci, states[ci]); drawGauge(c, ci, states[ci]); updateStats(ci, states[ci]); }
  });
  if (dirty) {
    CHARTS.forEach(ch => drawChart(ch, states, tNow));
    $("time").textContent = `t = ${fmt(tNow, 2)} / ${fmt(Ttotal, 1)} s`;
    $("scrub").value = Math.round(p * 1000);
    $("play").textContent = playing ? "Pause" : (p >= 1 ? "Replay" : "Play");
    dirty = false;
  }
}
function frame(now) {
  const dt = last == null ? 0.016 : Math.min(0.05, (now - last) / 1000); last = now;
  if (playing) {
    p = Math.min(1, p + dt * speed / Dbase); dirty = true;
    if (p >= 1) playing = false;
  }
  render(now, dt);
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- controls
$("play").onclick = () => { if (!playing && p >= 1) p = 0; playing = !playing; dirty = true; };
$("reset").onclick = () => { p = 0; playing = false; dirty = true; };
$("scrub").oninput = e => { p = e.target.value / 1000; playing = false; dirty = true; };
$("speed").onchange = e => { speed = parseFloat(e.target.value); };
$("stepf").onclick = () => { p = clamp(p + 0.01, 0, 1); playing = false; dirty = true; };
$("stepb").onclick = () => { p = clamp(p - 0.01, 0, 1); playing = false; dirty = true; };
cases.forEach((c, ci) => {                                            // drag the piston to scrub the run
  const cv = $("pis" + ci); let down = false;
  const scrubTo = e => {
    if (!c.geo) return;
    const r = cv.getBoundingClientRect(), y = e.clientY - r.top;
    const target = (c.geo.base - (y + c.geo.pth)) / c.geo.scale;           // piston height under the pointer
    let best = 0, bd = 1e99; const tp = p * Ttotal;
    for (let i = 0; i < c.t.length; i++) {
      const d = Math.abs(c.x[i] - target) + 1e-6 * Math.abs(c.t[i] - tp);
      if (d < bd) { bd = d; best = i; } }
    p = clamp(c.t[best] / Ttotal, 0, 1); playing = false; dirty = true; };
  cv.addEventListener("pointerdown", e => { down = true; cv.style.cursor = "grabbing"; cv.setPointerCapture(e.pointerId); scrubTo(e); });
  cv.addEventListener("pointermove", e => { if (down) scrubTo(e); });
  cv.addEventListener("pointerup", () => { down = false; cv.style.cursor = "grab"; });
});
CHARTS.filter(ch => ch.x === "t").forEach(ch => {                     // click/drag a time chart to scrub
  const seek = e => {
    const r = ch.cv.getBoundingClientRect();
    p = clamp((e.clientX - r.left - PAD.l) / (r.width - PAD.l - PAD.r), 0, 1); playing = false; dirty = true; };
  let down = false;
  ch.cv.addEventListener("pointerdown", e => { down = true; ch.cv.setPointerCapture(e.pointerId); seek(e); });
  ch.cv.addEventListener("pointermove", e => { if (down) seek(e); });
  ch.cv.addEventListener("pointerup", () => { down = false; });
});
window.__seek = t => { p = clamp(t / Ttotal, 0, 1); playing = false; dirty = true; };   // used by tests
window.__play = on => { playing = on; dirty = true; };

function setup() {
  document.querySelectorAll("canvas").forEach(cv => { cv._g = fit(cv); });
  dirty = true;
}
window.addEventListener("resize", setup);
setup();
requestAnimationFrame(frame);
</script></body></html>
"""
