"""
irrigation_html.py -- Browser-side animated scene for the solar drip irrigator.

Python hands the finished irrigation.IrrigationRun to the browser once (JSON); the browser
animates a hydraulic-press drip irrigator on a <canvas>: sun -> collector -> gas cylinder ->
rod -> water syringe -> check valve / split valve -> two plants. No physics lives here.
"""
import json
import numpy as np
import irrigation as irr

HEIGHT = 780


def render_html(run):
    r, d, res = run, run.design, run.res
    n = len(r.t)
    idx = np.arange(n) if n <= 500 else np.unique(np.linspace(0, n - 1, 500).astype(int))
    f = lambda a, k=5: [round(float(v), k) for v in np.asarray(a)[idx]]
    data = {
        "t": f(r.t, 4), "x": f(res.x), "T": f(res.T, 3), "P": f(res.P, 3), "V": f(res.V, 6),
        "water": f(r.water_l), "fern": f(r.fern_l), "tomato": f(r.tomato_l),
        "pw": f(r.p_water, 3), "sun": f(r.sun_kw, 4), "Q": f(res.Q), "W": f(res.W),
        "xmin": irr.X_MIN, "xmax": irr.X_MAX, "x0": float(res.x[0]),
        "ratio": float(d.ratio), "bore": float(d.bore_cm), "collector": float(d.collector_m2),
        "split": float(d.split_tomato), "capacity": float(d.capacity_l),
        "needFern": irr.PLANTS[0][1], "needTomato": irr.PLANTS[1][1], "tol": irr.TOL,
        "pdrip": irr.P_DRIP, "day": irr.DAY_SECONDS,
        "stop": bool(r.reached_stop), "maxErr": float(np.abs(res.energy_error).max()),
    }
    blob = json.dumps(data, separators=(",", ":"))
    return TEMPLATE.replace("__DATA__", blob)


TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 :root{--ink:#e6eaf2;--mute:#8d9ab3;--line:rgba(255,255,255,.1)}
 *{box-sizing:border-box} html,body{margin:0;background:transparent;color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
 .root{background:linear-gradient(170deg,#0b1220,#16213a);border:1px solid var(--line);border-radius:16px;padding:12px}
 canvas{width:100%;display:block;border-radius:12px}
 .bar{display:flex;gap:8px;align-items:center;margin:8px 2px 0;flex-wrap:wrap}
 button{background:#1e293b;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 12px;cursor:pointer;font-size:13px}
 button:hover{background:#2b3a55} input[type=range]{flex:1;min-width:140px;accent-color:#60a5fa}
 .stats{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-top:8px}
 .st{background:rgba(255,255,255,.05);border:1px solid var(--line);border-radius:10px;padding:6px 9px}
 .st b{display:block;font-size:11px;color:var(--mute);font-weight:500}.st span{font-size:16px;font-variant-numeric:tabular-nums}
 @media(max-width:700px){.stats{grid-template-columns:repeat(3,1fr)}}
</style></head><body><div class="root">
<canvas id="scene"></canvas>
<div class="bar"><button id="play">⏸ Pause</button><button id="rst">↺ Restart</button>
 <input id="seek" type="range" min="0" max="1000" value="0"><span id="clock" style="min-width:64px;text-align:right"></span>
 <label style="font-size:12px;color:var(--mute)">speed <select id="spd" style="background:#1e293b;color:#e6eaf2;border:1px solid var(--line);border-radius:6px">
 <option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label></div>
<div class="stats" id="stats"></div>
</div>
<script>
const D = __DATA__;
const cv = document.getElementById("scene"), g = cv.getContext("2d");
let W = 900, H = 520, dpr = 1;
function size(){ dpr = Math.min(2, window.devicePixelRatio||1); W = cv.clientWidth||900; H = Math.round(W*0.60);
  cv.width = W*dpr; cv.height = H*dpr; cv.style.height = H+"px"; g.setTransform(dpr,0,0,dpr,0,0); }
size(); addEventListener("resize", size);
const N = D.t.length, clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function at(a, tt){ const f=tt/D.day*(N-1); const i=clamp(Math.floor(f),0,N-2), u=clamp(f-i,0,1); return a[i]+(a[i+1]-a[i])*u; }
function tempRGB(T){ const u=clamp((T-280)/(900-280),0,1);
  const s=[[64,140,255],[250,204,21],[239,68,68]]; const k=u<.5?0:1, v=u<.5?u*2:(u-.5)*2;
  return s[k].map((c,i)=>Math.round(c+(s[k+1][i]-c)*v)); }
let tNow=0, playing=true, speed=1, last=performance.now(), drops=[], hold=0;
const stats=document.getElementById("stats");
const cells=[["Time","clk"],["Collector","kw"],["Gas T","T"],["Gas P","P"],["Water P","pw"],["Delivered","w"]];
stats.innerHTML = cells.map(c=>`<div class="st"><b>${c[0]}</b><span id="s_${c[1]}">–</span></div>`).join("");
const $=id=>document.getElementById(id);
$("play").onclick=()=>{playing=!playing;$("play").textContent=playing?"⏸ Pause":"▶ Play";};
$("rst").onclick=()=>{tNow=0;hold=0;drops=[];playing=true;$("play").textContent="⏸ Pause";};
$("seek").oninput=e=>{tNow=e.target.value/1000*D.day;playing=false;$("play").textContent="▶ Play";};
$("spd").onchange=e=>speed=+e.target.value;

function rr(x,y,w,h,r){g.beginPath();g.roundRect(x,y,w,h,r);}
function plant(cx, base, need, got, name, color, sc){
  const frac=clamp(got/need,0,1.3), ok=Math.abs(got-need)/need<=D.tol, over=got>need*(1+D.tol);
  // pot
  g.fillStyle="#9a5b3a"; g.beginPath(); g.moveTo(cx-34*sc,base-44*sc); g.lineTo(cx+34*sc,base-44*sc); g.lineTo(cx+26*sc,base); g.lineTo(cx-26*sc,base); g.closePath(); g.fill();
  // soil moisture
  const soil = clamp(frac,0,1); g.fillStyle=`rgb(${110-60*soil|0},${80-30*soil|0},${55-15*soil|0})`;
  rr(cx-32*sc,base-52*sc,64*sc,10*sc,3); g.fill();
  // stem + leaves grow with water
  const hgt=(24+60*clamp(frac,0,1))*sc, droop=1-clamp(frac*1.6,0,1);
  const lc = over? "#65a30d" : ok? "#22c55e" : `rgb(${130-80*frac|0},${150+20*frac|0},60)`;
  g.strokeStyle="#3f6212"; g.lineWidth=3*sc; g.beginPath(); g.moveTo(cx,base-52*sc); g.lineTo(cx,base-52*sc-hgt); g.stroke();
  const nl=name==="Fern"?7:5;
  for(let i=0;i<nl;i++){ const yy=base-52*sc-hgt*(0.25+0.75*i/(nl-1)), dir=i%2?1:-1, len=(16+22*clamp(frac,.15,1))*sc;
    g.fillStyle=lc; g.beginPath(); g.ellipse(cx+dir*len*.55, yy+droop*14*sc, len*.55, 5.5*sc, dir*(-0.5+droop*1.0), 0, 6.283); g.fill(); }
  if(name==="Tomato" && frac>.7){ g.fillStyle="#ef4444"; for(let i=0;i<Math.round(3*clamp(frac-.6,0,1)/.4);i++){g.beginPath();g.arc(cx+(i-1)*13*sc,base-52*sc-hgt*.45+6*sc,5*sc,0,6.283);g.fill();}}
  // label + gauge
  g.fillStyle="#e2e8f0"; g.font=`600 ${12*sc}px system-ui`; g.textAlign="center"; g.fillText(name,cx,base+16*sc);
  g.fillStyle="rgba(255,255,255,.12)"; rr(cx-34*sc,base+22*sc,68*sc,8*sc,4); g.fill();
  g.fillStyle=ok?"#22c55e":over?"#f59e0b":color; rr(cx-34*sc,base+22*sc,68*sc*clamp(frac/1.3,0,1),8*sc,4); g.fill();
  const tx=cx-34*sc+68*sc/1.3; g.fillStyle="#fff"; g.fillRect(tx-1,base+19*sc,2,14*sc);   // target tick at 100 %
  g.fillStyle=ok?"#86efac":"#cbd5e1"; g.font=`${11*sc}px system-ui`; g.fillText(`${got.toFixed(2)} / ${need.toFixed(2)} L`,cx,base+45*sc);
}
function draw(dt){
  g.clearRect(0,0,W,H); const s=W/900;
  const x=at(D.x,tNow), T=at(D.T,tNow), sunkw=at(D.sun,tNow), water=at(D.water,tNow);
  const fern=at(D.fern,tNow), tom=at(D.tomato,tNow), col=tempRGB(T);
  // sky + ground
  const hr=6+12*tNow/D.day, dayu=clamp(Math.sin(Math.PI*(hr-6)/12),0,1);
  const sky=g.createLinearGradient(0,0,0,H*.78); sky.addColorStop(0,`rgb(${18+40*dayu|0},${34+60*dayu|0},${70+80*dayu|0})`); sky.addColorStop(1,`rgb(${36+70*dayu|0},${56+80*dayu|0},${96+70*dayu|0})`);
  g.fillStyle=sky; g.fillRect(0,0,W,H);
  g.fillStyle="#3b2f24"; g.fillRect(0,H*.80,W,H*.20); g.fillStyle="#4d7c2f"; g.fillRect(0,H*.78,W,H*.025);
  // sun on an arc
  const ang=Math.PI*(1-(hr-6)/12), sx=W*.10+W*.80*(1-Math.cos(ang))/2*0.42, sy=H*.30-H*.22*Math.sin(Math.PI*(hr-6)/12);
  const sgr=g.createRadialGradient(sx,sy,4,sx,sy,60*s); sgr.addColorStop(0,"rgba(255,230,120,.95)"); sgr.addColorStop(1,"rgba(255,200,60,0)");
  g.fillStyle=sgr; g.beginPath(); g.arc(sx,sy,60*s,0,6.283); g.fill(); g.fillStyle="#fde047"; g.beginPath(); g.arc(sx,sy,15*s,0,6.283); g.fill();
  // collector (tilted panel) with glow ∝ power
  const pk=D.sun.reduce((a,b)=>Math.max(a,b),1e-9), cx0=W*.07, cy0=H*.52;
  g.save(); g.translate(cx0+45*s,cy0); g.rotate(-0.35);
  const cg=g.createLinearGradient(-45*s,0,45*s,0); cg.addColorStop(0,"#1e3a5f"); cg.addColorStop(1,`rgb(${40+200*clamp(sunkw/pk,0,1)|0},${70+60*clamp(sunkw/pk,0,1)|0},60)`);
  g.fillStyle=cg; rr(-45*s,-8*s,90*s,16*s,3); g.fill(); g.strokeStyle="#9fb0cc"; g.lineWidth=2; g.stroke(); g.restore();
  g.fillStyle="#cbd5e1"; g.font=`${11*s}px system-ui`; g.textAlign="center"; g.fillText(`collector ${D.collector.toFixed(2)} m²`,cx0+45*s,cy0+34*s);
  g.fillStyle="#fde68a"; g.fillText(`${sunkw.toFixed(2)} kW`,cx0+45*s,cy0+48*s);
  // sun rays to panel
  if(sunkw>0.01){ g.strokeStyle=`rgba(255,220,100,${.15+.5*sunkw/pk})`; g.lineWidth=1.5; g.setLineDash([6,6]); g.lineDashOffset=-performance.now()/40;
    g.beginPath(); g.moveTo(sx,sy+16*s); g.lineTo(cx0+45*s,cy0-12*s); g.stroke(); g.setLineDash([]); }
  // gas cylinder (horizontal)
  const gy=H*.45, gx0=W*.20, gLen=W*.24, gh=62*s, span=D.xmax;
  const pxP=gx0+gLen*(x/span);
  g.strokeStyle="#ef9a3b"; g.lineWidth=4*s; g.beginPath(); g.moveTo(cx0+88*s,cy0-10*s); g.bezierCurveTo(cx0+110*s,cy0-60*s,gx0-30*s,gy-70*s,gx0+20*s,gy-gh/2); g.stroke();
  const gg=g.createLinearGradient(0,gy-gh/2,0,gy+gh/2); gg.addColorStop(0,`rgba(${col},.55)`); gg.addColorStop(1,`rgba(${col},.95)`);
  g.save(); g.shadowColor=`rgba(${col},.7)`; g.shadowBlur=22; g.fillStyle=gg; g.fillRect(gx0,gy-gh/2,pxP-gx0,gh); g.restore();
  g.strokeStyle="#9fb0cc"; g.lineWidth=5*s; g.beginPath(); g.moveTo(gx0+gLen+10*s,gy-gh/2); g.lineTo(gx0,gy-gh/2); g.lineTo(gx0,gy+gh/2); g.lineTo(gx0+gLen+10*s,gy+gh/2); g.stroke();
  g.fillStyle="#fbbf24"; g.fillRect(gx0+gLen*D.xmax/span-3,gy-gh/2-2,4,gh+4);     // upper stop
  g.font=`${10*s}px system-ui`; g.textAlign="center"; g.fillText("upper stop",gx0+gLen-2,gy-gh/2-8*s);
  // molecules
  g.fillStyle="rgba(255,255,255,.85)"; const nm=26, t=performance.now()/1000, vs=Math.sqrt(T/300);
  for(let i=0;i<nm;i++){ const u=(Math.sin(i*12.9+t*1.7*vs*(1+i%3*.3))+1)/2, v=(Math.cos(i*7.3+t*2.1*vs*(1+i%4*.25))+1)/2;
    g.beginPath(); g.arc(gx0+6*s+u*(pxP-gx0-14*s),gy-gh/2+6*s+v*(gh-12*s),2*s,0,6.283); g.fill(); }
  // piston + rod
  const pg=g.createLinearGradient(pxP-8*s,0,pxP+8*s,0); pg.addColorStop(0,"#cbd5e1"); pg.addColorStop(1,"#4b5a74");
  g.fillStyle=pg; rr(pxP-6*s,gy-gh/2+3,12*s,gh-6,3); g.fill();
  const sx0=W*.50, syLen=W*.24, sh=34*s, plunger=sx0+(x-D.x0)/span*gLen;   // plunger travels the same stroke as the piston
  g.strokeStyle="#aab6cc"; g.lineWidth=7*s; g.beginPath(); g.moveTo(pxP,gy); g.lineTo(plunger,gy); g.stroke();
  // syringe barrel: water from plunger to nozzle
  g.fillStyle="rgba(96,165,250,.75)"; g.fillRect(plunger+0,gy-sh/2,sx0+syLen-plunger,sh);
  g.strokeStyle="#9fb0cc"; g.lineWidth=4*s; g.strokeRect(sx0,gy-sh/2,syLen,sh);
  g.fillStyle="#cbd5e1"; rr(plunger-5*s,gy-sh/2+2,10*s,sh-4,2); g.fill();
  g.font=`${11*s}px system-ui`; g.textAlign="center"; g.fillStyle="#cbd5e1"; g.fillText(`syringe Ø ${D.bore.toFixed(1)} cm  (A_w/A_g = ${D.ratio.toFixed(2)})`,sx0+syLen/2,gy+sh/2+18*s);
  g.fillText("gas cylinder",gx0+gLen/2,gy+gh/2+18*s);
  // water tank + check valve
  const tx=sx0+syLen*0.30, ty=H*.08;
  g.fillStyle="rgba(96,165,250,.35)"; rr(tx,ty,90*s,52*s,6); g.fill(); g.strokeStyle="#9fb0cc"; g.lineWidth=3; g.stroke();
  g.fillStyle="#bfdbfe"; g.font=`${11*s}px system-ui`; g.fillText("water tank",tx+45*s,ty+30*s);
  g.strokeStyle="#9fb0cc"; g.lineWidth=5*s; g.beginPath(); g.moveTo(tx+45*s,ty+52*s); g.lineTo(tx+45*s,gy-sh/2); g.stroke();
  g.fillStyle="#fbbf24"; g.beginPath(); g.moveTo(tx+37*s,ty+75*s); g.lineTo(tx+53*s,ty+75*s); g.lineTo(tx+45*s,ty+90*s); g.closePath(); g.fill(); g.fillText("check valve",tx+45*s+64*s,ty+86*s);
  // outlet pipe to split valve and the plants
  const ox=sx0+syLen, vx=W*.79, vy=gy+0, base=H*.80, fx=W*.74, tmx=W*.91;
  g.strokeStyle="#9fb0cc"; g.lineWidth=5*s; g.beginPath(); g.moveTo(ox,gy); g.lineTo(vx,vy); g.stroke();
  g.beginPath(); g.moveTo(vx,vy); g.lineTo(fx,base-190*s); g.moveTo(vx,vy); g.lineTo(tmx,base-190*s); g.stroke();
  g.fillStyle="#f472b6"; g.beginPath(); g.arc(vx,vy,8*s,0,6.283); g.fill(); g.fillStyle="#cbd5e1"; g.fillText(`split ${(100*(1-D.split)).toFixed(0)}% / ${(100*D.split).toFixed(0)}%`,vx,vy-14*s);
  // flow + drops
  const flow=(at(D.water,Math.min(D.day,tNow+0.15))-at(D.water,Math.max(0,tNow-0.15)))/0.3;
  if(playing&&flow>0.003){ const n=Math.min(3,Math.ceil(flow*40*dt*10)); for(let i=0;i<n;i++){ const who=Math.random()<D.split?1:0;
      drops.push({x:who?tmx:fx,y:base-188*s,vy:0,who}); } }
  g.fillStyle="#7dd3fc"; for(const d of drops){ d.vy+=900*dt*s; d.y+=d.vy*dt; g.beginPath(); g.ellipse(d.x,d.y,2.4*s,3.6*s,0,0,6.283); g.fill(); }
  drops=drops.filter(d=>d.y<base-60*s);
  plant(fx,base,D.needFern,fern,"Fern","#38bdf8",s); plant(tmx,base,D.needTomato,tom,"Tomato","#38bdf8",s);
  // title strip
  g.fillStyle="rgba(255,255,255,.85)"; g.font=`600 ${13*s}px system-ui`; g.textAlign="left"; g.fillText("Solar hydraulic-press drip irrigator",12*s,H*.07);
  if(D.stop&&tNow>=D.day-1e-6){ g.fillStyle="#fbbf24"; g.fillText("plunger reached the end of its stroke (syringe empty)",12*s,H*.07+18*s); }
}
function stats_(){ const T=at(D.T,tNow); $("s_clk").textContent=`${String(Math.floor(6+12*tNow/D.day)).padStart(2,"0")}:${String(Math.floor((6+12*tNow/D.day)%1*60)).padStart(2,"0")}`;
  $("s_kw").textContent=at(D.sun,tNow).toFixed(2)+" kW"; $("s_T").textContent=T.toFixed(0)+" K"; $("s_P").textContent=at(D.P,tNow).toFixed(0)+" kPa";
  $("s_pw").textContent=at(D.pw,tNow).toFixed(0)+" kPa"; $("s_w").textContent=at(D.water,tNow).toFixed(2)+" L";
  $("clock").textContent=$("s_clk").textContent; $("seek").value=Math.round(tNow/D.day*1000); }
function frame(now){ const dt=Math.min(.05,(now-last)/1000); last=now;
  if(playing){ tNow+=dt*speed*(D.day/14); if(tNow>=D.day){ tNow=D.day; hold+=dt; if(hold>2.5){tNow=0;hold=0;drops=[];} } }
  draw(dt); stats_(); requestAnimationFrame(frame); }
requestAnimationFrame(frame);
</script></body></html>"""
