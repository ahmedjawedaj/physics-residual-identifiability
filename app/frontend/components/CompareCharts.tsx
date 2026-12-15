"use client";
import { useState } from "react";
import type { Run } from "@/lib/api";
import { column, errorField, nodeCount, rmsPerFrame, rmseAll } from "@/lib/series";
import SyncChart from "./SyncChart";

/** Overlays two executed runs on one clock: error over time, and error per node. Only meaningful when the reference is shared. */
export default function CompareCharts({ a, b }: { a: Run; b: Run }) {
  const [frame, setFrame] = useState(0);
  const ta = a.trajectory, tb = b.trajectory;
  if (!ta || !tb || ta.time.length !== tb.time.length) return <div className="compare-note" data-testid="compare-no-overlay">The two runs have different horizons, so their curves cannot share one time axis.</div>;
  const ea = errorField(a), eb = errorField(b), n = Math.min(nodeCount(a), nodeCount(b));
  const perNode = (e: number[][]) => Array.from({ length: n }, (_, j) => rmseAll(column(e, j).map(v => [v])));
  const na = perNode(ea), nb = perNode(eb), worst = Math.max(...na, ...nb, 1e-12);
  return (
    <div className="compare-charts" data-testid="compare-charts">
      <SyncChart testId="compare-error" title="Position error, RMS over nodes" unit="generalized units" time={ta.time} frame={frame} onSeek={setFrame} width={1000}
        series={[{ label: a.model_id, values: rmsPerFrame(ea), color: "#62dedc" }, { label: b.model_id, values: rmsPerFrame(eb), color: "#eab778", dash: "5 3" }]}
        note="Each curve is that model against the solver reference of its own run. Click to move the shared cursor." />
      <div className="node-bars" data-testid="compare-nodes">
        <span className="chart-title">Position RMSE per node <small>whole horizon</small></span>
        {na.map((v, j) => (
          <div className="node-bar" key={j}>
            <span>node {j + 1}</span>
            <div><i style={{ width: `${(v / worst) * 100}%`, background: "#62dedc" }} /><i style={{ width: `${(nb[j] / worst) * 100}%`, background: "#eab778" }} /></div>
            <b data-testid={`compare-node-${j + 1}`}>{v.toExponential(2)} / {nb[j].toExponential(2)}</b>
          </div>
        ))}
        <small>Left value: {a.model_id}. Right value: {b.model_id}.</small>
      </div>
    </div>
  );
}
