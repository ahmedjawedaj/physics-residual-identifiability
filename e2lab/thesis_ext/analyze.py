"""Cluster-aware, reproducible analysis of independent E2 benchmarks."""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np

def cluster_bootstrap(values,draws=10000,seed=771):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():raise ValueError('requires independent draws')
    rng=np.random.default_rng(seed)
    sample=x[rng.integers(0,len(x),(draws,len(x)))].mean(axis=1)
    return [float(np.quantile(sample,.025)),float(np.quantile(sample,.975))]

def signflip_paired(values):
    """Exact sign randomization, conditional on exchangeability/symmetry."""
    x=np.asarray(values,dtype=float)
    if not len(x) or len(x)>20:raise ValueError('unsupported draw count')
    observed=abs(np.mean(x))
    vals=np.array([abs(np.mean(x*np.array(signs))) for signs in itertools.product((-1,1),repeat=len(x))])
    return float(np.mean(vals>=observed-1e-12))

def duffing_operational(allrows):
    splits=['test','ood_excitation','ood_parameters']
    models=['physics','neural','hybrid','correct_form']
    seeds=sorted(set(int(r['dataset_seed']) for r in allrows))
    if len(seeds)!=5:raise ValueError('expected five independent data draws')
    summary={'dataset_draws':seeds,'models':models,'splits':{},'important_limitations':[
        'Only five independent dataset draws; no publication-grade inferential precision.',
        'Optimizer seeds share each dataset; clustered uncertainty is computed over datasets, not trajectories.',
        'Noisy fully observed initial state is available for this Duffing benchmark; this is not the partially-observed four-cart task.',
        'Correct-form baseline assumes the correct equation family, an oracle structural privilege.',
        'Parameter-shift tests are zero-shot and do not pass new physical coefficients to models.'
    ]}
    lookup={(r['dataset_seed'],r['split'],r['model'],r['optimizer_seed']):r for r in allrows}
    for split in splits:
        vals={}
        for kind in models:
            per=[]
            for draw in seeds:
                items=[r['rmse_position'] for r in allrows if r['dataset_seed']==draw and r['model']==kind and r['split']==split]
                if len(items)!=2:raise ValueError(f'missing optimizer seed {draw} {split} {kind}')
                per.append(float(np.mean(items)))
            vals[kind]=per
        valsummary={k:{'mean_position_rmse':float(np.mean(v)),'sd_across_datasets':float(np.std(v,ddof=1)),
                       'bootstrap95_draws':cluster_bootstrap(v),'per_dataset':v} for k,v in vals.items()}
        for compare in (('hybrid','neural'),('hybrid','physics'),('correct_form','hybrid')):
            a,b=compare;d=np.asarray(vals[a])-np.asarray(vals[b])
            valsummary[f'paired_{a}_minus_{b}']={'mean_difference':float(np.mean(d)),
                'bootstrap95_draws':cluster_bootstrap(d),'exact_signflip_two_sided_p':signflip_paired(d),
                'independent_draw_differences':d.tolist()}
        summary['splits'][split]=valsummary
    return summary

def ukf_summary(rows):
    draws=sorted(set(r['draw'] for r in rows));result={'draws':draws,'cases':{},
        'limitations':['Three independent source draws; interval estimates are descriptive.',
        'Both short and long history forecast from identical time origin.',
        'Uses frozen previously trained four-cart models; not trained on Stuttgart official data.',
        'UKF is an established method and is not an original contribution.']}
    for split in ['id','ood']:
      for noise in [0.03,0.1]:
        for model in ['structured','hybrid']:
          groups={}
          for history in [20,40]:
            x=[next(r['rmse'] for r in rows if r['draw']==d and r['split']==split and r['noise']==noise and r['model']==model and r['history']==history) for d in draws]
            groups[str(history)]={'mean_rmse':float(np.mean(x)),'per_draw':x,'bootstrap95':cluster_bootstrap(x)}
          delta=np.array(groups['40']['per_draw'])-np.array(groups['20']['per_draw'])
          groups['paired_40_minus_20']={'mean':float(delta.mean()),'values':delta.tolist(),
                'bootstrap95':cluster_bootstrap(delta),'signflip_p':signflip_paired(delta)}
          result['cases'][f'{split}_{model}_noise{noise}']=groups
    return result

def create_plots(summary,ukf,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models=['physics','neural','hybrid','correct_form'];labels=['Physics only','Neural','Hybrid','Correct form']
    fig,ax=plt.subplots(figsize=(8.4,4.5));x=np.arange(3);width=.19
    for j,m in enumerate(models):
        means=[summary['splits'][split][m]['mean_position_rmse'] for split in ['test','ood_excitation','ood_parameters']]
        ax.bar(x+(j-1.5)*width,means,width,label=labels[j])
    ax.set_xticks(x,['In-distribution','High excitation','Changed physics'])
    ax.set_ylabel('Position RMSE (lower is better)')
    ax.set_title('Duffing benchmark: 5 data draws × 2 optimizer seeds')
    ax.legend(fontsize=8,ncol=2);ax.grid(axis='y',alpha=.25);fig.tight_layout()
    fig.savefig(out/'duffing_operational_comparison.png',dpi=175);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.5))
    labels=['ID, low noise','ID, high noise','OOD, low noise','OOD, high noise']
    for model in ('structured','hybrid'):
        for h in (20,40):
            vals=[ukf['cases'][f'{split}_{model}_noise{noise}'][str(h)]['mean_rmse'] for split in ('id','ood') for noise in (.03,.1)]
            ax.plot(np.arange(4),vals,marker='o',label=f'{model}, {h} obs')
    ax.set_xticks(np.arange(4),labels);ax.set_ylabel('30-step output RMSE')
    ax.set_title('Fixed-origin state inference: observation history and noise')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'ukf_history_noise_robustness.png',dpi=175);plt.close(fig)

def run(base,out):
    base=Path(base);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=json.loads((base/'external_bench/thesis_duffing_operational_v1/ALL_RESULTS.json').read_text())
    u=json.loads((base/'external_bench/thesis_ukf_v1/ALL_RESULTS.json').read_text())
    ds=duffing_operational(d);us=ukf_summary(u)
    (out/'DUFFING_CLUSTER_ANALYSIS.json').write_text(json.dumps(ds,indent=2))
    (out/'UKF_CLUSTER_ANALYSIS.json').write_text(json.dumps(us,indent=2))
    create_plots(ds,us,out)
    return ds,us
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='.');p.add_argument('--out',required=True)
    a=p.parse_args();run(a.base,a.out)
