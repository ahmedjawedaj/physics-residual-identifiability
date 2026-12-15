"""Aggregate saved post-hoc lambda-sweep runs without retraining.
Selection uses only mean validation MSE; test is summarized afterward.
"""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def summarize(root='.'):
    root=Path(root)
    data=[json.loads(p.read_text()) for p in sorted((root/'results'/'sensitivity_runs').glob('*.json'))]
    if len(data)!=24:
        raise RuntimeError(f'Incomplete 2 x 4 x 3 sensitivity grid: {len(data)} of 24')
    output={'study_type':'post-hoc exploratory sensitivity, not preregistered or independent',
            'selection_rule':'minimize mean seed validation MSE within each regime before inspecting test metrics',
            'training_budget':'160 optimizer updates; same architecture and data; fixed neural initialization seeds',
            'n_runs':len(data),'analysis':{}}
    for regime in ('R1','R2'):
        by_lam=defaultdict(list)
        for d in data:
            if d['regime']==regime:by_lam[d['lambda']].append(d)
        rows=[]
        for lam in sorted(by_lam):
            v=by_lam[lam]
            if len(v)!=3:raise ValueError((regime,lam,len(v)))
            rows.append({'lambda':lam,'validation_mse_mean':float(np.mean([d['validation_mse'] for d in v])),
                'estimated_k_mean':float(np.mean([d['estimated_k'] for d in v])),
                'estimated_k_sample_sd':float(np.std([d['estimated_k'] for d in v],ddof=1)),
                'test_rmse_200_mean':float(np.mean([d['heldout_rmse_200'] for d in v])),
                'test_rmse_200_sample_sd':float(np.std([d['heldout_rmse_200'] for d in v],ddof=1))})
        best=min(rows,key=lambda x:x['validation_mse_mean'])
        output['analysis'][regime]={'grid':rows,'selected_lambda_by_validation':best['lambda']}
    (root/'results'/'sensitivity_summary.json').write_text(json.dumps(output,indent=2))
    fig,ax=plt.subplots(figsize=(8.8,4.2))
    for regime in ('R1','R2'):
        rows=output['analysis'][regime]['grid']
        xs=[r['lambda']+0.00013 for r in rows] # plot zero slightly above zero for log axis
        ys=[r['test_rmse_200_mean'] for r in rows]
        ax.plot(xs,ys,marker='o',label=f'{regime}: step-200 test RMSE')
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Projection penalty coefficient (lambda, log scale; zero plotted near origin)')
    ax.set_ylabel('Mean held-out step-200 RMSE (log scale)')
    ax.set_title('Post-hoc M4 penalty sensitivity: three training seeds per setting')
    ax.legend();fig.tight_layout();fig.savefig(root/'figures'/'regularization_sensitivity.png',dpi=170);plt.close(fig)
    print(json.dumps({rg: {'selected':v['selected_lambda_by_validation'], 'values':[(z['lambda'],round(z['estimated_k_mean'],3),round(z['test_rmse_200_mean'],5)) for z in v['grid']]} for rg,v in output['analysis'].items()},indent=2))
    return output
if __name__=='__main__':summarize('.')
