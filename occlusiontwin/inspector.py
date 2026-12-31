"""Generate a portable offline replay viewer; no remote assets or services."""
import json
from pathlib import Path

TEMPLATE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OcclusionTwin replay inspector</title>
<style>
:root{color-scheme:dark;font:14px system-ui,sans-serif;background:#101923;color:#e9eef2}
body{margin:0;padding:24px;max-width:1250px;margin-inline:auto}
header{display:flex;align-items:end;justify-content:space-between;gap:20px;margin-bottom:20px}
h1{font-size:25px;margin:0 0 5px}p{margin:0;color:#a8b6c0}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(220px,1fr);gap:18px}
section,aside{background:#172530;border:1px solid #304450;border-radius:12px;padding:18px}
canvas{display:block;width:100%;aspect-ratio:3 / 2;background:#0d151d;border-radius:8px}
.controls{display:flex;align-items:center;gap:12px;margin-top:16px;flex-wrap:wrap}
input{flex:1;accent-color:#65dbbf;min-width:120px}select,button{font:inherit;background:#243946;color:#e9eef2;border:1px solid #49606c;border-radius:6px;padding:8px 12px}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #65dbbf}
dl{margin:0}dt{font-size:12px;color:#a0b3bf;margin-top:14px}dd{font-size:17px;margin:3px 0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.good{color:#65dbbf}.warn{color:#ffbd78}.legend{display:flex;gap:15px;flex-wrap:wrap;margin-top:13px;font-size:12px;color:#a8b6c0}
.swatch{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:50%}
@media(max-width:760px){body{padding:14px}main{grid-template-columns:1fr}header{display:block}}
</style>
<header><div><h1>OcclusionTwin / Replay</h1><p>Perception, belief and control in a paired simulated scene.</p></div><label>Controller <select id="mode" aria-label="Controller"></select></label></header>
<main><section><canvas id="map" width="900" height="600" aria-label="World map: simulation ground truth, tracked robot and obstacle, goal and uncertainty envelope"></canvas>
<div class="controls"><button id="play" aria-label="Play replay">Play</button><input id="step" aria-label="Replay frame" type="range" min="0" value="0"><output id="time"></output></div>
<div class="legend"><span><i class="swatch" style="background:#65dbbf"></i>Robot belief</span><span><i class="swatch" style="background:#ff886f"></i>Obstacle belief / uncertainty</span><span><i class="swatch" style="background:#bae590"></i>Goal</span><span>Dashed = evaluator truth</span></div>
</section><aside><dl><dt>Calibration</dt><dd id="cal"></dd><dt>Plan</dt><dd id="plan"></dd><dt>Obstacle measurement age</dt><dd id="age"></dd><dt>Obstacle position sigma</dt><dd id="sigma"></dd><dt>Rejected trajectories</dt><dd id="rejected"></dd><dt>Command magnitude</dt><dd id="speed"></dd><dt>Minimum true clearance so far</dt><dd id="clearance"></dd><dt>Outcome</dt><dd id="outcome"></dd></dl></aside></main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const replay=JSON.parse(document.getElementById("data").textContent);
const mode=document.getElementById("mode"),step=document.getElementById("step"),play=document.getElementById("play");
const canvas=document.getElementById("map"),ctx=canvas.getContext("2d"),scale=canvas.width/3;
Object.keys(replay).forEach(k=>{const o=document.createElement("option");o.value=k;o.textContent=k;mode.append(o)});
if(replay.belief)mode.value="belief";
let timer=null;
function text(id,value,bad=false){const e=document.getElementById(id);e.textContent=value;e.className=bad?"warn":"good"}
function circle(p,r,stroke,fill=null,dash=[]){if(!p)return;ctx.beginPath();ctx.arc(p[0]*scale,p[1]*scale,r*scale,0,Math.PI*2);ctx.setLineDash(dash);ctx.lineWidth=2;ctx.strokeStyle=stroke;if(fill){ctx.fillStyle=fill;ctx.fill()}ctx.stroke();ctx.setLineDash([])}
function path(points,stroke,dash=[]){if(!points.length)return;ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0]*scale,p[1]*scale):ctx.moveTo(p[0]*scale,p[1]*scale));ctx.strokeStyle=stroke;ctx.lineWidth=3;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])}
function draw(){const rows=replay[mode.value].trace;step.max=rows.length-1;step.value=Math.min(+step.value,rows.length-1);const i=+step.value,r=rows[i],b=r.belief;
ctx.fillStyle="#0e1922";ctx.fillRect(0,0,canvas.width,canvas.height);
ctx.strokeStyle="#223542";ctx.lineWidth=1;for(let x=0;x<=3;x+=.25){ctx.beginPath();ctx.moveTo(x*scale,0);ctx.lineTo(x*scale,600);ctx.stroke()}for(let y=0;y<=2;y+=.25){ctx.beginPath();ctx.moveTo(0,y*scale);ctx.lineTo(900,y*scale);ctx.stroke()}
path(rows.slice(0,i+1).map(a=>a.truth.robot),"#758d9a",[6,5]);path(rows.slice(0,i+1).map(a=>a.truth.obstacle),"#bb776c",[5,5]);
circle(r.truth.robot,.115,"#a2b6c4",null,[5,4]);circle(r.truth.obstacle,.155,"#df978b",null,[5,4]);circle(r.truth.goal,.12,"#bae590","#bae59022");
if(b.robot){circle(b.robot.xy,.115,"#65dbbf","#65dbbf33");circle(b.robot.xy,Math.max(.015,2*b.robot.position_sigma),"#65dbbf",null,[3,3]);const p=b.robot.xy,c=r.plan.command;path([p,[p[0]+c[0]*.45,p[1]+c[1]*.45]],"#65dbbf")}
if(b.obstacle){circle(b.obstacle.xy,.155,"#ff886f","#ff886f33");circle(b.obstacle.xy,.155+2*b.obstacle.position_sigma,"#ff886f",null,[5,4])}
document.getElementById("time").textContent=r.t.toFixed(1)+" s";
text("cal",r.perception.calibrated?"Verified":r.perception.reason,!r.perception.calibrated);text("plan",r.plan.state,r.plan.state!=="mpc"&&r.plan.state!=="direct");
text("age",b.obstacle?b.obstacle.age.toFixed(2)+" s":"Uninitialized",!b.obstacle||b.obstacle.age>.8);text("sigma",b.obstacle?(100*b.obstacle.position_sigma).toFixed(1)+" cm":"—");
text("rejected",r.plan.rejected+" / "+r.plan.candidates);text("speed",Math.hypot(...r.plan.command).toFixed(2)+" m/s");
text("clearance",(100*r.outcome.min_clearance_m).toFixed(1)+" cm",r.outcome.collision);text("outcome",r.outcome.collision?"Collision":r.outcome.goal?"Goal reached":"In progress",r.outcome.collision)}
function stop(){if(timer!==null)clearInterval(timer);timer=null;play.textContent="Play"}
play.addEventListener("click",()=>{if(timer!==null){stop();return}if(+step.value>=+step.max)step.value=0;play.textContent="Pause";timer=setInterval(()=>{if(+step.value>=+step.max){stop();return}step.value=+step.value+1;draw()},100)});
step.addEventListener("input",draw);mode.addEventListener("change",()=>{stop();step.value=0;draw()});draw();
</script></html>'''

def generate(paired,path):
    """Reduce replay payload to fields the viewer actually consumes."""
    data={}
    for mode,entry in paired.items():
        data[mode]={"trace":[{k:r[k] for k in ("t","truth","perception","belief","plan","outcome")} for r in entry["trace"]]}
    packed=json.dumps(data,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(TEMPLATE.replace("__DATA__",packed))
