"""Optional Exudyn cross-engine parity harness.

UNEXECUTED IN THE AUTHORING RUNTIME: Exudyn is not installed.
Requires `pip install exudyn`. The current Exudyn documented interfaces are
Node1D, Mass1D, MarkerNodeCoordinate, CoordinateSpringDamper, SensorNode.
This does not substitute for an actual cross-engine validation run.
"""
import argparse,json
import numpy as np
from .physics import graph,initial_state,simulate,REGIMES


def simulate_exudyn(y0,edges,params,steps=201,end=10.):
    try:
        import exudyn as exu
        from exudyn.itemInterface import (Node1D,Mass1D,MarkerNodeCoordinate,
                                          CoordinateSpringDamper,SensorNode)
    except ImportError as exc:
        raise RuntimeError('Exudyn unavailable; parity has NOT been executed. Install exudyn first.') from exc
    n=len(y0)//2
    sc=exu.SystemContainer();mbs=sc.AddSystem()
    nodes=[];markers=[]
    for i in range(n):
        node=mbs.AddNode(Node1D(referenceCoordinates=[0.],
                               initialCoordinates=[float(y0[i])],
                               initialVelocities=[float(y0[n+i])]))
        mbs.AddObject(Mass1D(nodeNumber=node,mass=1.))
        marker=mbs.AddMarker(MarkerNodeCoordinate(nodeNumber=node,coordinate=0))
        nodes.append(node);markers.append(marker)
    def spring_force(mbs,t,itemNumber,displacement,velocity,stiffness,damping,offset):
        d=displacement-offset
        return (stiffness+params['delta_k'])*d+damping*velocity+params['beta']*d**3
    for i,j in edges:
        mbs.AddObject(CoordinateSpringDamper(markerNumbers=[markers[int(i)],markers[int(j)]],
                  stiffness=float(params['k']),damping=float(params['c']),
                  springForceUserFunction=spring_force))
    q_sensors=[];v_sensors=[]
    for node in nodes:
        q_sensors.append(mbs.AddSensor(SensorNode(nodeNumber=node,storeInternal=True,
                                  outputVariableType=exu.OutputVariableType.Coordinates)))
        v_sensors.append(mbs.AddSensor(SensorNode(nodeNumber=node,storeInternal=True,
                                  outputVariableType=exu.OutputVariableType.Coordinates_t)))
    mbs.Assemble()
    settings=exu.SimulationSettings()
    settings.timeIntegration.numberOfSteps=steps-1
    settings.timeIntegration.endTime=end
    settings.solutionSettings.writeSolutionToFile=False
    settings.timeIntegration.verboseMode=0
    mbs.SolveDynamic(simulationSettings=settings)
    ref_times=np.linspace(0,end,steps)
    result=np.zeros((steps,2,n),dtype=np.float64)
    for i in range(n):
        qs=np.asarray(mbs.GetSensorStoredData(q_sensors[i]),dtype=float)
        vs=np.asarray(mbs.GetSensorStoredData(v_sensors[i]),dtype=float)
        if qs.ndim!=2 or vs.ndim!=2 or qs.shape[1]<2 or vs.shape[1]<2:
            raise RuntimeError('Unexpected Exudyn sensor data format; cannot claim parity')
        if qs.shape[0]!=steps or vs.shape[0]!=steps:
            raise RuntimeError(f'Expected {steps} stored sensor steps, got {qs.shape[0]}, {vs.shape[0]}')
        if np.max(np.abs(qs[:,0]-ref_times))>2e-6 or np.max(np.abs(vs[:,0]-ref_times))>2e-6:
            raise RuntimeError('Exudyn sensor times do not match the comparison time grid')
        result[:,0,i]=qs[:,1];result[:,1,i]=vs[:,1]
    return result


def check(n=6,end=2.,steps=401):
    rng=np.random.default_rng(651);edges=graph('chain',n)
    y0=initial_state(rng,n)
    report=[]
    for regime,params in REGIMES.items():
        _,ref=simulate(y0,edges,regime,steps=steps,end=end)
        sim=simulate_exudyn(y0,edges,params,steps=steps,end=end)
        report.append({'regime':regime,'max_abs_state':float(np.max(np.abs(sim-ref))),
                       'rms_state':float(np.sqrt(np.mean((sim-ref)**2))),
                       'pass_tolerance_1e-3':bool(np.max(np.abs(sim-ref))<1e-3)})
    return {'tested_in_external_engine':True,'rows':report}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='exudyn_parity_result.json')
    a=p.parse_args()
    report=check()
    with open(a.output,'w') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
