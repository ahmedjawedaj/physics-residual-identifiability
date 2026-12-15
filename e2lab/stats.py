"""Cluster-aware uncertainty with small independent training-dataset clusters.

Five independent data seeds are the top-level resampling unit; optimizer seeds
and trajectories nested within a dataset are not counted as independent studies.
"""
from pathlib import Path
import json
import numpy as np


def cluster_bootstrap(values,iterations=20000,seed=659):
    x=np.asarray(values,float)
    if x.ndim!=1 or len(x)<3:raise ValueError('Need >=3 independent clusters')
    rng=np.random.default_rng(seed)
    boot=x[rng.integers(0,len(x),size=(iterations,len(x)))].mean(axis=1)
    return {'mean':float(x.mean()),'lower_95':float(np.quantile(boot,.025)),
            'upper_95':float(np.quantile(boot,.975)),
            'n_independent_data_seeds':int(len(x)),
            'method':'percentile bootstrap, cluster = training data seed',
            'caveat':'Only five independent data seeds; intervals are exploratory and can understate tail uncertainty.'}


def analyze(root):
    root=Path(root);p=root/'runs'/'cycle10_multidata';rows=json.loads((p/'multidata_test_results.json').read_text())
    result=[]
    for reg in ('R1','R2'):
        for metric in ('position_rmse_200','velocity_rmse_200','fitted_k'):
            by_reg=[r for r in rows if r['regime']==reg]
            seeds=sorted({r['data_seed'] for r in by_reg})
            M2=[];M4=[]
            for d in seeds:
                M2.append(float(np.mean([r[metric] for r in by_reg if r['data_seed']==d and r['variant']=='M2'])))
                M4.append(float(np.mean([r[metric] for r in by_reg if r['data_seed']==d and r['variant']=='M4'])))
            result.append({'regime':reg,'metric':metric,'M2':cluster_bootstrap(M2),
                           'M4':cluster_bootstrap(M4),
                           'paired_M4_minus_M2':cluster_bootstrap(np.asarray(M4)-np.asarray(M2))})
    (p/'cluster_bootstrap_summary.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();print(json.dumps(analyze(a.root),indent=2))
