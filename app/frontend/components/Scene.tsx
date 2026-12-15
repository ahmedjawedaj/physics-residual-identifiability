"use client";
import type { Run } from "@/lib/api";

function coil(x1:number,x2:number,y:number,turns=8,amp=12){
  if(x2-x1<22)return `M ${x1} ${y} L ${x2} ${y}`;
  const start=x1+10,end=x2-10,step=(end-start)/(turns*2);
  let d=`M ${x1} ${y} L ${start} ${y}`;
  for(let i=1;i<turns*2;i++)d+=` L ${start+i*step} ${y+(i%2?amp:-amp)}`;
  return `${d} L ${end} ${y} L ${x2} ${y}`;
}

export default function Scene({run,frame,showReference,showForces,selected,onSelect,selectedEdge=-1,onSelectEdge}:{run:Run;frame:number;showReference:boolean;showForces:boolean;selected:number;onSelect:(node:number)=>void;selectedEdge?:number;onSelectEdge?:(edge:number)=>void}){
  const prediction=run.trajectory.prediction.position[frame]||[];
  const reference=run.trajectory.reference.position[frame]||[];
  const known=run.trajectory.forces.known[frame]||[];
  const learned=run.trajectory.forces.learned[frame]||[];
  const count=prediction.length;
  const spacing=770/Math.max(1,count-1),base=115;
  const px=(i:number,q:number)=>base+i*spacing+Math.max(-1.7,Math.min(1.7,q))*43;
  return <div className="rig-scene">
    <svg viewBox="0 0 1000 500" role="group" aria-label={`Trained ${run.model_id} predicted spring mass positions at frame ${frame} with ${showReference?"reference overlay":"reference hidden"}`}>
      <defs>
        <pattern id="rig-grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M 40 0 L 0 0 0 40" fill="none" stroke="#38515c" strokeOpacity=".15"/></pattern>
        <linearGradient id="rig-floor" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#28414a"/><stop offset="1" stopColor="#0e1c24"/></linearGradient>
        <filter id="rig-glow"><feGaussianBlur stdDeviation="8"/></filter>
      </defs>
      <rect width="1000" height="500" fill="#0b1b22"/><rect width="1000" height="500" fill="url(#rig-grid)"/>
      <path d="M 54 320 H 946" stroke="#38505a" strokeWidth="3"/><path d="M 54 333 H 946" stroke="#172b34" strokeWidth="12"/>
      <rect x="50" y="205" width="17" height="137" rx="3" fill="url(#rig-floor)" stroke="#62858c"/><path d="M 68 258 H 95" stroke="#71949c" strokeWidth="4"/>
      {Array.from({length:count},(_,i)=><g key={`tick-${i}`}><path d={`M ${base+i*spacing} 341 v 13`} stroke="#47616a"/><text x={base+i*spacing} y="378" textAnchor="middle" className="rig-axis">{String(i+1).padStart(2,"0")}</text></g>)}
      {run.trajectory.edges.map(([a,b],index)=>{
        if(a>=count||b>=count)return null;
        const left=Math.min(a,b),right=Math.max(a,b),x1=px(left,prediction[left])+27,x2=px(right,prediction[right])-27;
        const adjacent=right-left===1;
        return <g key={`spring-${index}`}>
          {adjacent?<><path d={coil(x1,x2,276)} stroke="#65e0e7" strokeOpacity=".15" strokeWidth="14" fill="none" filter="url(#rig-glow)"/><path d={coil(x1,x2,276)} stroke={selectedEdge===index?"#f2bc72":"#80e7e9"} strokeWidth={selectedEdge===index?4.5:3} strokeLinecap="round" strokeLinejoin="round" fill="none" pointerEvents="none"/></>:<path d={`M ${x1} 264 Q ${(x1+x2)/2} ${155-Math.min(65,(right-left)*8)} ${x2} 264`} stroke="#80e7e9" strokeWidth="2.5" fill="none" strokeDasharray="5 5"/>}
          {showForces&&adjacent&&<g><rect x={(x1+x2)/2-26} y="207" width="52" height="7" rx="3" fill="#233a42"/><rect x={(x1+x2)/2-26} y="207" width={Math.min(52,Math.abs(Number(known[index]||0))*30)} height="7" rx="3" fill="#57dce5"/><rect x={(x1+x2)/2-26} y="219" width={Math.min(52,Math.abs(Number(learned[index]||0))*30)} height="5" rx="2" fill="#bda2ff"/></g>}
          {adjacent&&onSelectEdge&&<rect x={x1} y={246} width={Math.max(8,x2-x1)} height={60} fill="transparent" className="rig-edge-hit" role="button" tabIndex={0} aria-label={`Select edge ${index+1}, nodes ${a+1} to ${b+1}`} aria-pressed={selectedEdge===index} data-testid={`edge-${index}`} onClick={()=>onSelectEdge(index)} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();onSelectEdge(index);}}}/>}
        </g>;
      })}
      {showReference&&reference.map((q,i)=><g key={`reference-${i}`} transform={`translate(${px(i,q)},276)`}><rect x="-25" y="-29" width="50" height="51" rx="7" fill="none" stroke="#f2c280" strokeWidth="2" strokeDasharray="5 4" opacity=".85"/><path d="M 0 -41 V -29" stroke="#f2c280" strokeWidth="2"/></g>)}
      {prediction.map((q,i)=><g key={`mass-${i}`} transform={`translate(${px(i,q)},276)`} className="rig-node" role="button" tabIndex={0} aria-pressed={selected===i} aria-label={`Select node ${i+1}`} data-testid={`node-${i}`} onClick={()=>onSelect(i)} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();onSelect(i);}}}><ellipse cy="51" rx="30" ry="6" fill="#35d2d9" opacity=".17"/><rect x="-28" y="-32" width="56" height="56" rx="9" fill={selected===i?"#1f5360":"#183943"} stroke={selected===i?"#f4fdff":"#72e6e8"} strokeWidth={selected===i?3.5:2}/><path d="M -22 -25 H 22" stroke="#b3fbf8" strokeOpacity=".4"/><circle cx="-15" cy="30" r="8" fill="#20323a" stroke="#789da3" strokeWidth="2"/><circle cx="15" cy="30" r="8" fill="#20323a" stroke="#789da3" strokeWidth="2"/><text y="1" textAnchor="middle" className="rig-cart-label">m{i+1}</text></g>)}
      <text x="56" y="56" className="rig-kicker">COUPLED MASS ARRAY  /  TRAINED MODEL OUTPUT (COMPLETED RUN)</text>
      <text x="56" y="91" className="rig-title">{run.model_id}</text>
      <text x="944" y="57" textAnchor="end" className="rig-readout">{String(frame).padStart(3,"0")} / {String(run.trajectory.time.length-1).padStart(3,"0")}</text>
      <path d="M 52 421 H 948" stroke="#34505b" strokeOpacity=".6"/>
      <text x="56" y="449" className="rig-caption">CART X = BASE + 43 PX PER UNIT (CLAMPED AT ±1.7)</text>
      <text x="56" y="471" className="rig-caption">SOLID CART = TRAINED MODEL  ·  DASHED AMBER BOX = NUMERICAL REFERENCE (DOP853)</text>
      <text x="56" y="491" className="rig-caption">FORCE BARS, PER EDGE:  CYAN = KNOWN PHYSICS  ·  VIOLET = LEARNED RESIDUAL</text>
      <text x="944" y="449" textAnchor="end" className="rig-caption">SCHEMATIC • NOT SPATIAL SPRING GEOMETRY</text>
    </svg>
  </div>;
}
