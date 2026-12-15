"""Export true and trained-model trajectories into a standalone offline HTML demo.
No fake animation frames: all positions come from the saved experiment artifacts.
"""
from pathlib import Path
import json, sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2lab.models import GraphDynamics,rollout
from e2lab.rigorous import fit_oracle_regime,rollout_parametric

root=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
scenarios={}
for regime in ('R0','R1','R2'):
    with np.load(root/'data'/f'{regime}_test.npz') as f:
        truth=f['states'][:3];edges=f['edges'].copy();dt=float(f['dt'])
    with np.load(root/'data'/f'{regime}_train.npz') as f:
        train=f['states']
    m={}
    for name in ('M0','M2','M4'):
        pkg=torch.load(root/'runs'/'cycle9_fair'/regime/name/'seed_11'/'model.pt',map_location='cpu',weights_only=True)
        model=GraphDynamics(pkg['variant'],hidden=pkg['hidden']);model.load_state_dict(pkg['weights']);model.eval()
        with torch.no_grad():m[name]=rollout(model,torch.from_numpy(truth[:,0]),torch.from_numpy(edges),dt,200).numpy()
    fitted=fit_oracle_regime(train,edges,dt,regime)
    m['O1']=rollout_parametric(truth[:,0],edges,dt,200,fitted['coefficients'])
    scenarios[regime]={'times':[round(float(i*dt),3) for i in range(201)],
      'edges':edges.tolist(),
      'truth':np.round(truth.astype(float),6).tolist(),
      'models':{n:np.round(x.astype(float),6).tolist() for n,x in m.items()},
      'k_oracle':round(fitted['coefficients']['k'],6)}
html=r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Verified Physics Replay</title>
<style>body{margin:0;background:#101825;color:#e8eef9;font-family:system-ui,-apple-system,sans-serif}header{padding:24px 30px;border-bottom:1px solid #34425d}h1{margin:0 0 8px;font-size:25px}.sub{color:#a8b8d4;max-width:950px;line-height:1.5}section{max-width:1110px;margin:22px auto;padding:0 22px}.controls{display:flex;flex-wrap:wrap;gap:15px;align-items:center;background:#1a2537;padding:16px;border-radius:10px}label{color:#bbcae4}select,input,button{padding:8px;border:1px solid #53617a;border-radius:6px;background:#0d1524;color:#f7f9fd}input[type=range]{width:240px}.board{background:#162133;border:1px solid #334157;border-radius:10px;padding:14px;margin-top:14px}.panel{margin-bottom:9px}.panelhead{display:flex;justify-content:space-between;font-size:14px;color:#d1dbee;margin-bottom:3px}canvas{width:100%;height:70px;border-radius:7px;background:#0c1523}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin:14px 0}.stat{background:#1c2b40;padding:12px;border-radius:8px}.val{font-size:20px;font-weight:700;margin-top:3px}.foot{color:#91a7c4;font-size:12px;padding:12px 0;line-height:1.5}</style></head><body>
<header><h1>Physics / Neural Dynamics Replay</h1><div class="sub">Real saved experiments: six coupled scalar coordinates, true SciPy trajectories and validation-selected M0/M2/M4 checkpoints. O1 is a privileged correct-form mechanistic baseline fitted from observed trajectories. This is <b>replay</b>, not live numerical integration or Unity physics.</div></header>
<section><div class="controls"><label>Regime <select id="regime"><option>R0</option><option>R1</option><option>R2</option></select></label><label>Trajectory <select id="sample"><option value="0">1</option><option value="1">2</option><option value="2">3</option></select></label><button id="toggle">▶ Play</button><label>Speed <select id="speed"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label><label>Time <input id="step" type="range" min="0" max="200" value="0"/></label><strong id="time">t = 0.00</strong></div>
<div id="board" class="board"></div><div id="stats" class="stats"></div><div class="foot">Every model is shown on the same physical time axis. Horizontal node positions are fixed topology anchors; vertical offsets visualize generalized displacements, not 3-D spring lengths. Errors shown are per-frame position RMSE against the reference. No new simulation or parameter estimation occurs when you change the controls.</div></section>
<script>const DATA=__DATA__;let running=false,step=0,last=0;const colors={truth:'#6bd6ce',M0:'#e4bd56',M2:'#7ea8fa',M4:'#f48991',O1:'#d5b7ff'};const names={truth:'Reference dynamics',M0:'M0 – physics-only',M2:'M2 – unconstrained hybrid',M4:'M4 – projection-constrained',O1:'O1 – correct-form oracle'};
const sel=id=>document.getElementById(id);let canv={};function mk(){const host=sel('board');host.innerHTML='';for(const key of Object.keys(names)){let div=document.createElement('div');div.className='panel';div.innerHTML=`<div class="panelhead"><b style="color:${colors[key]}">${names[key]}</b><span id="err_${key}"></span></div><canvas id="cv_${key}" width="1050" height="75"></canvas>`;host.append(div);canv[key]=sel('cv_'+key)}}
function render(){const reg=sel('regime').value,samp=+sel('sample').value,d=DATA[reg];sel('time').textContent=`t = ${d.times[step].toFixed(2)} / 10.00 s`;sel('step').value=step;const truth=d.truth[samp][step][0];let stats=[];for(const [key,label] of Object.entries(names)){const q=(key==='truth'?d.truth:d.models[key])[samp][step][0];const c=canv[key],ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#40536f';ctx.beginPath();ctx.moveTo(0,38);ctx.lineTo(1050,38);ctx.stroke();const xs=q.map((_,i)=>65+i*183);ctx.lineWidth=2;ctx.strokeStyle=colors[key];ctx.beginPath();for(let i=0;i<d.edges.length;i++){let [a,b]=d.edges[i];ctx.moveTo(xs[a],37-q[a]*42);ctx.lineTo(xs[b],37-q[b]*42)}ctx.stroke();for(let i=0;i<xs.length;i++){ctx.fillStyle=colors[key];ctx.beginPath();ctx.arc(xs[i],37-q[i]*42,7,0,2*Math.PI);ctx.fill();ctx.fillStyle='#c5d0e5';ctx.font='11px system-ui';ctx.fillText(i+1,xs[i]-3,70)}const err=Math.sqrt(q.reduce((tot,x,i)=>tot+(x-truth[i])**2,0)/q.length);sel('err_'+key).textContent=key==='truth'?'Ground truth':`Position RMSE: ${err.toFixed(5)}`;if(key!=='truth')stats.push({name:label,e:err})}sel('stats').innerHTML=stats.map(o=>`<div class="stat"><div>${o.name}</div><div class="val">${o.e.toFixed(5)}</div></div>`).join('')}
function tick(ts){if(running){if(ts-last>Math.max(18,60/(+sel('speed').value))){step=(step+1)%201;last=ts;render()}requestAnimationFrame(tick)}}sel('toggle').onclick=()=>{running=!running;sel('toggle').textContent=running?'⏸ Pause':'▶ Play';if(running)requestAnimationFrame(tick)};sel('step').oninput=e=>{step=+e.target.value;render()};for(let id of ['regime','sample'])sel(id).onchange=()=>{step=0;render()};mk();render();
</script></body></html>'''
path=root/'demo'/'Physics_Replay.html'
path.write_text(html.replace('__DATA__',json.dumps(scenarios,separators=(',',':'))),encoding='utf-8')
print(path,round(path.stat().st_size/1024),'KB')
