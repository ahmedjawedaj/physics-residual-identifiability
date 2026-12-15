"use client";
import { useEffect,useRef,useState } from "react";
import { ArrowRight,ChevronsRight,Move,Pause,Play,RotateCcw,SlidersHorizontal,Zap } from "lucide-react";
import { DT,accel,energies as values,pendulumPeriod,referenceStep,springConstants,springExact,step,type Method,type Mode,type Motion,type Params as Parameters } from "@/lib/physics";

type Sample={t:number;q:number;v:number;kinetic:number;potential:number;total:number};
type Check={ref:number;refMax:number;exact:number|null;exactMax:number|null;drift:number};
const defaults:Parameters={mass:1.2,stiffness:6,damping:.18,gravity:9.81,length:1.15,initial:.75};
const speeds=[.25,.5,1,2];
const noCheck:Check={ref:0,refMax:0,exact:null,exactMax:null,drift:0};
const sci=(x:number)=>x===0?"0":x<1e-3?x.toExponential(1):x.toFixed(x<.1?4:3);

function springPath(x1:number,x2:number,y:number){
  const start=x1+17,end=Math.max(start+8,x2-15),step=(end-start)/22;
  let path="M "+x1+" "+y+" L "+start+" "+y;
  for(let i=1;i<22;i++)path+=" L "+(start+i*step)+" "+(y+(i%2?18:-18));
  return path+" L "+end+" "+y+" L "+x2+" "+y;
}
function Slider({label,value,min,max,step,unit,onChange}:{label:string;value:number;min:number;max:number;step:number;unit:string;onChange:(v:number)=>void}){
  return <label className="studio-slider"><span>{label}<strong>{value.toFixed(step<.1?2:step<1?1:0)} <small>{unit}</small></strong></span><input type="range" min={min} max={max} step={step} value={value} onChange={e=>onChange(Number(e.target.value))}/><span className="slider-ends"><small>{min} {unit}</small><small>{max} {unit}</small></span></label>;
}
export default function PhysicsStudio({onOpenModel}:{onOpenModel:()=>void}){
  const [mode,setMode]=useState<Mode>("spring");
  const [method,setMethod]=useState<Method>("rk4");
  const [p,setP]=useState<Parameters>(defaults);
  const [running,setRunning]=useState(true);
  useEffect(()=>{if(typeof window!=="undefined"&&window.matchMedia?.("(prefers-reduced-motion: reduce)").matches)setRunning(false);},[]);
  const [speed,setSpeed]=useState(1);
  const [motion,setMotion]=useState<Motion>({q:defaults.initial,v:0,t:0});
  const [history,setHistory]=useState<Sample[]>([]);
  const [check,setCheck]=useState<Check>(noCheck);
  const state=useRef<Motion>({q:defaults.initial,v:0,t:0});
  const shadow=useRef<Motion>({q:defaults.initial,v:0,t:0});
  const base=useRef<{m:Motion;e:number;refMax:number;exactMax:number}>({m:state.current,e:0,refMax:0,exactMax:0});
  const live=useRef({running:true,speed:1,p,mode,method});
  const dragging=useRef(false);
  const graphTime=useRef(0);
  live.current={running,speed,p,mode,method};
  /** Restart the error bookkeeping from the current state (after any change that breaks the comparison). */
  const sync=(pp:Parameters=live.current.p,mm:Mode=live.current.mode)=>{
    const s=state.current;
    shadow.current={...s};
    base.current={m:{...s},e:values(mm,pp,s).total,refMax:0,exactMax:0};
    setCheck(noCheck);
  };
  const measure=(pp:Parameters,mm:Mode):Check=>{
    const s=state.current,b=base.current;
    const ref=Math.abs(s.q-shadow.current.q);
    b.refMax=Math.max(b.refMax,ref);
    let exact:number|null=null;
    if(mm==="spring"){exact=Math.abs(s.q-springExact(pp,b.m.q,b.m.v,s.t-b.m.t).q);b.exactMax=Math.max(b.exactMax,exact);}
    const drift=b.e>1e-12?(values(mm,pp,s).total-b.e)/b.e:0;
    return {ref,refMax:b.refMax,exact,exactMax:mm==="spring"?b.exactMax:null,drift};
  };
  const publish=()=>{
    const {p:pp,mode:mm}=live.current;
    setMotion({...state.current});setCheck(measure(pp,mm));
  };
  const record=()=>{
    const {p:pp,mode:mm}=live.current,s=state.current,e=values(mm,pp,s);
    graphTime.current=s.t;
    setHistory(old=>[...old.slice(-239),{t:s.t,q:s.q,v:s.v,kinetic:e.kinetic,potential:e.potential,total:e.total}]);
  };
  const advance=(n:number)=>{
    const {p:pp,mode:mm,method:me}=live.current;
    for(let i=0;i<n;i++){
      state.current=step(mm,pp,state.current,DT,me);
      shadow.current=referenceStep(mm,pp,shadow.current,DT);
    }
  };
  const update=(key:keyof Parameters,value:number)=>{
    if(key==="initial"){const next={...p,initial:value};setP(next);restart(mode,next);return;}
    setP(old=>({...old,[key]:value}));
  };
  const restart=(nextMode:Mode=mode,next:Parameters=p)=>{
    state.current={q:next.initial,v:0,t:0};
    setMotion(state.current);setHistory([]);graphTime.current=0;
    sync(next,nextMode);
  };
  const changeMode=(next:Mode)=>{
    const nextP={...p,initial:next==="spring"?defaults.initial:Math.min(p.initial,1.4)};
    setMode(next);setP(nextP);setRunning(true);restart(next,nextP);
  };
  const changeMethod=(next:Method)=>{setMethod(next);restart(mode,p);};
  useEffect(()=>{sync(p,mode);},[mode,p,method]);
  useEffect(()=>{
    let id=0,last=0,accumulator=0;
    const tick=(now:number)=>{
      if(last===0)last=now;
      const elapsed=Math.min(.05,(now-last)/1000);last=now;
      const L=live.current;
      if(L.running&&!dragging.current){
        accumulator+=elapsed*L.speed;
        let n=0;
        while(accumulator>=DT&&n<30){accumulator-=DT;n++;}
        if(n>0){advance(n);publish();if(state.current.t-graphTime.current>=.045)record();}
      }
      id=requestAnimationFrame(tick);
    };
    id=requestAnimationFrame(tick);
    return()=>cancelAnimationFrame(id);
  },[]);
  const onDrag=(e:React.PointerEvent<SVGSVGElement>)=>{
    if(!dragging.current)return;
    const rect=e.currentTarget.getBoundingClientRect();
    const x=(e.clientX-rect.left)*1000/rect.width,y=(e.clientY-rect.top)*540/rect.height;
    const q=mode==="spring"?Math.max(-1.6,Math.min(1.6,(x-520)/165)):Math.max(-3.0,Math.min(3.0,Math.atan2(x-500,y-125)));
    state.current={...state.current,q,v:0};setMotion({...state.current});
  };
  const startDrag=(e:React.PointerEvent<SVGGElement>)=>{e.currentTarget.ownerSVGElement?.setPointerCapture(e.pointerId);dragging.current=true;setRunning(false);};
  const endDrag=()=>{if(dragging.current){dragging.current=false;sync();record();}};
  const stepOnce=()=>{setRunning(false);advance(1);publish();record();};
  const impulse=()=>{state.current={...state.current,v:state.current.v+(mode==="spring"?1.25:.7)};sync();publish();setRunning(true);};
  const rewind=(index:number)=>{
    const s=history[index];if(!s)return;
    state.current={q:s.q,v:s.v,t:s.t};setHistory(history.slice(0,index+1));graphTime.current=s.t;
    setRunning(false);sync();setMotion({...state.current});
  };
  const spring=mode==="spring"?springConstants(p):null;
  const period=mode==="pendulum"&&p.damping===0?pendulumPeriod(p,Math.min(Math.abs(p.initial),3.1)):null;
  const e=values(mode,p,motion),x=520+motion.q*165;
  const lengthPx=170+p.length*95,bobX=500+lengthPx*Math.sin(motion.q),bobY=125+lengthPx*Math.cos(motion.q);
  const graphMax=Math.max(1,...history.map(v=>v.total))*1.14;
  const graph=(key:"kinetic"|"potential"|"total")=>history.map((v,i)=>(i/Math.max(1,history.length-1)*920)+","+(112-v[key]/graphMax*97)).join(" ");
  return <main className="studio">
    <div className="studio-intro"><div><span className="studio-overline">PHYSCOPE / INTERACTIVE PHYSICS STUDIO</span><h1>Make the physics move.</h1><p>Change the forces. Drag the apparatus. Watch motion and energy respond in real time.</p></div><div className="studio-intro-right"><span className="studio-live"><span/> NUMERICAL SIMULATION</span><span>Fixed step 1/120 s · {method==="rk4"?"4th order Runge-Kutta":"semi implicit Euler"}</span></div></div>
    <div className="studio-grid">
      <section className="studio-stage">
        <div className="studio-stage-head"><div className="studio-modes"><button className={mode==="spring"?"selected":""} aria-pressed={mode==="spring"} onClick={()=>changeMode("spring")}>01 <strong>Spring + mass</strong></button><button className={mode==="pendulum"?"selected":""} aria-pressed={mode==="pendulum"} onClick={()=>changeMode("pendulum")}>02 <strong>Pendulum</strong></button></div><span className="studio-sim-label">PHYSICS SIMULATION · NO TRAINED MODEL</span></div>
        <div className="apparatus"><svg viewBox="0 0 1000 540" role="img" aria-label={mode==="spring"?"Interactive spring and mass apparatus":"Interactive pendulum apparatus"} onPointerMove={onDrag} onPointerUp={endDrag} onPointerCancel={endDrag}>
          <defs><pattern id="studio-grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M 40 0 H 0 V 40" fill="none" stroke="#82a5ac" strokeOpacity=".11"/></pattern><linearGradient id="cart-body" x1="0" y1="0" x2="1" y2="1"><stop stopColor="#d7f6ee"/><stop offset=".5" stopColor="#89c9c4"/><stop offset="1" stopColor="#3f777b"/></linearGradient><radialGradient id="bob-body"><stop stopColor="#fff2c4"/><stop offset=".38" stopColor="#eebf7e"/><stop offset="1" stopColor="#9e6546"/></radialGradient><filter id="studio-glow"><feGaussianBlur stdDeviation="17"/></filter></defs>
          <rect width="1000" height="540" fill="#091720"/><rect width="1000" height="540" fill="url(#studio-grid)"/>
          <text x="52" y="53" className="apparatus-kicker">SYSTEM / {mode==="spring"?"HARMONIC OSCILLATOR":"NONLINEAR PENDULUM"}</text><text x="946" y="53" textAnchor="end" className="apparatus-time">t = {motion.t.toFixed(2)} s</text>
          {mode==="spring"?<g>
            <path d="M 70 365 H 925" stroke="#527079" strokeWidth="4"/><path d="M 70 382 H 925" stroke="#152e37" strokeWidth="26"/><path d="M 520 227 V 405" stroke="#d9bd82" strokeDasharray="6 8" strokeOpacity=".47"/><text x="520" y="425" textAnchor="middle" className="apparatus-secondary">EQUILIBRIUM</text>
            <rect x="92" y="224" width="30" height="160" rx="4" fill="#243a43" stroke="#84a8aa"/><path d="M 123 300 H 158" stroke="#a9c8c5" strokeWidth="7"/>
            <path d={springPath(158,x-61,305)} fill="none" stroke="#6cffff" strokeOpacity=".3" strokeWidth="18" filter="url(#studio-glow)"/><path d={springPath(158,x-61,305)} fill="none" stroke="#a0e5df" strokeWidth="6" strokeLinejoin="round" strokeLinecap="round"/>
            <g transform={"translate("+x+",298)"} className="draggable" onPointerDown={startDrag}><ellipse cx="0" cy="93" rx="62" ry="14" fill="#50e3dc" opacity=".18" filter="url(#studio-glow)"/><rect x="-61" y="-59" width="122" height="119" rx="16" fill="url(#cart-body)" stroke="#e3ffef" strokeWidth="2"/><path d="M -50 -44 H 50" stroke="#f5fff8" strokeOpacity=".72" strokeWidth="3"/><rect x="-36" y="-15" width="72" height="38" rx="6" fill="#17404b" opacity=".7"/><text x="0" y="10" textAnchor="middle" className="apparatus-mass">{p.mass.toFixed(1)} kg</text><circle cx="-36" cy="69" r="14" fill="#1f3942" stroke="#95c7c4" strokeWidth="4"/><circle cx="36" cy="69" r="14" fill="#1f3942" stroke="#95c7c4" strokeWidth="4"/></g>
            <path d={"M 520 188 H "+x} stroke="#f0bf7d" strokeWidth="2"/><path d={"M 520 178 v 20 M "+x+" 178 v 20"} stroke="#f0bf7d" strokeWidth="2"/><text x={(520+x)/2} y="168" textAnchor="middle" className="apparatus-value">x = {motion.q.toFixed(2)} m</text>
            <text x="100" y="468" className="apparatus-secondary">FIXED ANCHOR</text><text x="905" y="468" textAnchor="end" className="apparatus-secondary">DRAG MASS TO DISPLACE</text>
          </g>:<g>
            <path d="M 326 118 H 674" stroke="#59737d" strokeWidth="18" strokeLinecap="round"/><path d={"M 500 126 V "+(125+lengthPx)} stroke="#d9bd82" strokeDasharray="6 8" strokeOpacity=".42"/><path d={"M 500 125 L "+bobX+" "+bobY} stroke="#dce7df" strokeWidth="5"/><path d={"M 500 125 L "+bobX+" "+bobY} stroke="#90ece5" strokeWidth="16" strokeOpacity=".18" filter="url(#studio-glow)"/><circle cx="500" cy="125" r="16" fill="#b9d8d3" stroke="#f6fff4" strokeWidth="3"/><path d={"M 500 190 A 65 65 0 0 1 "+(500+65*Math.sin(motion.q))+" "+(125+65*Math.cos(motion.q))} fill="none" stroke="#efc785" strokeWidth="2"/><text x="946" y="82" textAnchor="end" className="apparatus-value">θ = {(motion.q*180/Math.PI).toFixed(1)}°</text>
            <g className="draggable" onPointerDown={startDrag}><circle cx={bobX} cy={bobY} r="49" fill="#f4b96e" opacity=".2" filter="url(#studio-glow)"/><circle cx={bobX} cy={bobY} r="37" fill="url(#bob-body)" stroke="#ffe9b8" strokeWidth="3"/><circle cx={bobX-11} cy={bobY-12} r="8" fill="#fff2cf" opacity=".35"/></g>
            <path d="M 125 445 H 875" stroke="#3a555e" strokeWidth="2"/><text x="118" y="479" className="apparatus-secondary">GRAVITY ↓ {p.gravity.toFixed(2)} m/s²</text><text x="882" y="479" textAnchor="end" className="apparatus-secondary">DRAG BOB TO SET ANGLE</text>
          </g>}
        </svg></div>
        <div className="studio-transport"><button className="transport-primary" onClick={()=>setRunning(v=>!v)}>{running?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}{running?"Pause motion":"Play motion"}</button><button onClick={stepOnce} title="Advance one solver step (1/120 s)"><ChevronsRight size={16}/> Step</button><button onClick={()=>{restart();}}><RotateCcw size={16}/> Reset</button><button onClick={impulse}><Zap size={16}/> Add impulse</button><span className="speed-group" role="group" aria-label="Playback speed">{speeds.map(s=><button key={s} className={speed===s?"selected":""} aria-pressed={speed===s} onClick={()=>setSpeed(s)}>{s}×</button>)}</span><span className="drag-hint"><Move size={15}/> Drag the {mode==="spring"?"mass":"bob"} directly</span></div>
        {history.length>1&&<label className="scrub"><span>Rewind to <strong>t = {motion.t.toFixed(2)} s</strong></span><input type="range" min={0} max={history.length-1} step={1} value={history.length-1} onChange={e=>rewind(Number(e.target.value))} aria-label="Rewind simulation"/></label>}
        <div className="studio-chart"><div className="chart-head"><div><span className="studio-overline">ENERGY / LIVE TRACE</span><strong>{e.total.toFixed(3)} J</strong></div><div className="chart-legend"><span><i className="total"/> Total</span><span><i className="kinetic"/> Kinetic</span><span><i className="potential"/> Potential</span></div></div><svg viewBox="0 0 920 120" preserveAspectRatio="none" role="img" aria-label="Live kinetic potential and total energy traces"><path d="M 0 112 H 920 M 0 60 H 920 M 0 8 H 920" stroke="#6e8b90" strokeOpacity=".15"/>{history.length>1&&<><polyline points={graph("total")} fill="none" stroke="#dbedf0" strokeWidth="2"/><polyline points={graph("kinetic")} fill="none" stroke="#62dedc" strokeWidth="2"/><polyline points={graph("potential")} fill="none" stroke="#eab778" strokeWidth="2"/></>}</svg><div className="chart-foot"><span>{mode==="spring"?"E = ½mv² + ½kx²":"E = ½mL²ω² + mgL(1 − cos θ)"}</span><span>LAST {Math.min(history.length,240)} SAMPLES</span></div></div>
      </section>
      <aside className="studio-sidebar" aria-label="Studio sections"><div className="studio-settings-head"><SlidersHorizontal size={17}/><div><span className="studio-overline">EXPERIMENT CONTROLS</span><h2>Shape the system</h2></div></div><p className="studio-side-note">Changes apply to the live numerical simulation and restart its error check. Dragging pauses it so you can set a starting state.</p>
        <Slider label="Mass" value={p.mass} min={.3} max={3} step={.1} unit="kg" onChange={v=>update("mass",v)}/>
        {mode==="spring"?<Slider label="Spring stiffness" value={p.stiffness} min={.5} max={20} step={.1} unit="N/m" onChange={v=>update("stiffness",v)}/>:<><Slider label="Rod length" value={p.length} min={.5} max={1.8} step={.05} unit="m" onChange={v=>update("length",v)}/><Slider label="Gravity" value={p.gravity} min={1} max={18} step={.1} unit="m/s²" onChange={v=>update("gravity",v)}/></>}
        <Slider label="Damping" value={p.damping} min={0} max={2} step={.01} unit="N·s/m" onChange={v=>update("damping",v)}/>
        {mode==="spring"?<Slider label="Starting displacement" value={p.initial} min={-1.5} max={1.5} step={.05} unit="m" onChange={v=>update("initial",v)}/>:<Slider label="Starting angle" value={p.initial} min={.1} max={3} step={.05} unit="rad" onChange={v=>update("initial",v)}/>}
        <div className="solver-card"><span className="studio-overline">SOLVER / NUMERICAL ACCURACY</span>
          <div className="solver-pick" role="group" aria-label="Integration method"><button className={method==="rk4"?"selected":""} aria-pressed={method==="rk4"} onClick={()=>changeMethod("rk4")}>RK4</button><button className={method==="symplectic"?"selected":""} aria-pressed={method==="symplectic"} onClick={()=>changeMethod("symplectic")}>Semi implicit Euler</button></div>
          <dl><div><dt>Error vs fine-step reference</dt><dd>{sci(check.ref)} <small>max {sci(check.refMax)}</small></dd></div>
          {check.exact!==null&&<div><dt>Error vs closed form</dt><dd>{sci(check.exact)} <small>max {sci(check.exactMax??0)}</small></dd></div>}
          <div><dt>Energy change since start</dt><dd>{(check.drift*100).toFixed(p.damping===0?4:1)} %</dd></div></dl>
          <p>Errors are measured in {mode==="spring"?"metres":"radians"} since the last start, drag, impulse or parameter change. The reference is the same equations integrated with 16 times smaller steps{check.exact!==null?", and the closed form is the exact damped oscillator solution":""}. These numbers describe the simulation only.</p>
          {spring&&<p className="solver-facts">ω₀ = {spring.omega0.toFixed(3)} rad/s · ζ = {spring.zeta.toFixed(3)} · {spring.regime} · undamped period {spring.period.toFixed(3)} s</p>}
          {period!==null&&<p className="solver-facts">Exact period for this amplitude {period.toFixed(3)} s, small swing period {(2*Math.PI*Math.sqrt(p.length/p.gravity)).toFixed(3)} s</p>}
        </div>
        <div className="studio-presets"><span className="studio-overline">QUICK CONDITIONS</span><div><button onClick={()=>{const n={...p,damping:0};setP(n);restart(mode,n);}}>No damping</button><button onClick={()=>{const n={...p,damping:1.3};setP(n);restart(mode,n);}}>Heavy damping</button><button onClick={()=>{const n={...defaults,initial:mode==="spring"?defaults.initial:1.2};setP(n);restart(mode,n);}}>Baseline</button></div></div>
        <div className="studio-readouts"><span className="studio-overline">STATE VECTOR / NOW</span><div><span>{mode==="spring"?"Displacement":"Angle"}</span><strong>{mode==="spring"?motion.q.toFixed(3)+" m":(motion.q*180/Math.PI).toFixed(2)+"°"}</strong></div><div><span>{mode==="spring"?"Velocity":"Angular velocity"}</span><strong>{motion.v.toFixed(3)} {mode==="spring"?"m/s":"rad/s"}</strong></div><div><span>{mode==="spring"?"Net force":"Torque"}</span><strong>{e.force.toFixed(3)} {mode==="spring"?"N":"N·m"}</strong></div></div>
        <div className="studio-model-link"><span className="studio-overline">TRAINED MODEL / SEPARATE EXPERIMENT</span><h3>See what the network learned.</h3><p>The checkpoints were trained on coupled scalar spring graphs. Run one to compare its prediction with a held-out reference and inspect hashes and logs.</p><button onClick={onOpenModel}>Open model lab <ArrowRight size={16}/></button></div>
      </aside>
    </div>
    <div className="studio-disclosure"><strong>Scope of evidence</strong><span>Everything on this page is a numerical simulation of a textbook equation, computed in your browser. No trained model is involved and no data was measured. Only the Model Lab uses trained checkpoints, frozen hashes and held-out data. Changing studio parameters does not retrain or evaluate a model.</span></div>
  </main>;
}
