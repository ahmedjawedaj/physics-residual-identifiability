"""Group-aware analysis of Phase 13 exploratory and prospective comparisons.

Independent data draw = statistical unit, optimizer seeds are repeated fits within
that draw; we do not count 32 trajectories or 2 fits as independent datasets.
"""
from __future__ import annotations
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .duffing import Settings,read
from .orthogonal_baseline import load_projected

SPLITS=('test','ood_excitation','ood_parameters')
NAMES={'test':'Ordinary test','ood_excitation':'High excitation','ood_parameters':'Changed physical law'}

def exact_sign_flip(delta):
    d=np.asarray(delta,dtype=float)
    if len(d)>18:raise ValueError('too many exhaustive sign combinations')
    observed=abs(float(np.mean(d)))
    means=np.asarray([abs(float(np.mean(d*np.array(s)))) for s in itertools.product((-1,1),repeat=len(d))])
    return float(np.mean(means >= observed-1e-12))

def cluster_bootstrap(delta,seed=22590,reps=20000):
    d=np.asarray(delta,dtype=float)
    rng=np.random.default_rng(seed)
    sample=d[rng.integers(0,len(d),size=(reps,len(d)))].mean(axis=1)
    return [float(x) for x in np.quantile(sample,[.025,.975])]

def aggregate_rows(rows,kind):
    a=pd.DataFrame(rows)
    if 'model' not in a.columns:a['model']=a['kind']
    a=a[a.model==kind].copy()
    if a.empty:raise ValueError(f'missing {kind}')
    return a

def analyze_pair(a,b):
    """a/b = dataframes for alternative method/control, with same dataset/seed/split."""
    grouped=a.groupby(['dataset_seed','split'])['rmse_position'].mean().unstack()
    other=b.groupby(['dataset_seed','split'])['rmse_position'].mean().unstack()
    if list(grouped.index)!=list(other.index):raise ValueError('unpaired datasets')
    out={}
    for split in SPLITS:
        delta=grouped[split].values-other[split].values
        ratio=grouped[split].values / other[split].values
        out[split]={'datasets':len(delta),'alternative_mean':float(grouped[split].mean()),
            'control_mean':float(other[split].mean()),'mean_difference':float(np.mean(delta)),
            'paired_dataset_differences':delta.tolist(),'wins_lower_error':int(np.sum(delta<0)),
            'relative_mean_improvement_pct':100*(1-float(grouped[split].mean()/other[split].mean())),
            'exact_two_sided_signflip_p':exact_sign_flip(delta),
            '95pct_cluster_bootstrap_interval_for_mean_difference':cluster_bootstrap(delta)}
    return out

def empirical_oracle_targets(base,dataset_name,draws,seeds):
    """Oracle diagnostic: evaluate missing-force law on observed TRAIN anchors only AFTER training."""
    root=Path(base);arr=[]
    for draw in draws:
        droot=root/'external_bench'/dataset_name/'datasets'/str(draw)
        for seed in seeds:
            ckparent='thesis_orth_v1' if dataset_name=='thesis_duffing_v1' else 'thesis_duffing_prospective13'
            ckroot=(root/'external_bench'/ckparent/'checkpoints'/str(draw))
            mdl=load_projected(droot,ckroot,seed)
            anchors=mdl.anchors.cpu().numpy();x,v=anchors[:,0],anchors[:,1]
            s=Settings()
            missing=-s.c*v-s.beta*x**3
            alpha_oracle=float(np.sum(x*missing)/np.sum(x*x))
            # selected k = k- E[x*g]/E[x²] on this TRAIN observation distribution.
            arr.append({'dataset_seed':draw,'optimizer_seed':seed,'oracle_projection_k_on_measured_anchors':s.k-alpha_oracle,
                'model_fitted_k':float(np.exp(float(mdl.logk.detach().cpu()))),
                'anchor_residual_orthogonality':float(np.sum(x*mdl.residual(mdl.anchors).detach().cpu().numpy())/np.sum(x*x))})
    return arr

def run(base:Path):
    base=Path(base);ext=base/'external_bench'
    o=json.loads((ext/'thesis_orth_v1'/'ALL_RESULTS.json').read_text())
    historic=json.loads((ext/'thesis_duffing_operational_v1'/'ALL_RESULTS.json').read_text())
    new=json.loads((ext/'thesis_duffing_prospective13'/'ALL_RESULTS.json').read_text())
    oldorth=aggregate_rows(o,'hybrid_orth');oldhy=aggregate_rows(historic,'hybrid')
    neworth=aggregate_rows(new,'hybrid_orth');newhy=aggregate_rows(new,'hybrid');newform=aggregate_rows(new,'correct_form')
    report={'source':'locally generated Duffing; no real-world external-data results',
      'exploratory_original_draws':analyze_pair(oldorth,oldhy),
      'prospective_frozen_draws':analyze_pair(neworth,newhy),
      'prospective_orth_vs_correct_form':analyze_pair(neworth,newform),
      'prospective_k_estimates':{k:float(v.k_estimated.mean()) for k,v in [('hybrid',newhy),('hybrid_orth',neworth),('correct_form',newform)]},
      'physical_k_true':1.1,
      'prospective_orthogonality_and_oracle_projection':empirical_oracle_targets(base,'thesis_duffing_prospective13',[1401,1402,1403,1404,1405],[11,23]),
      'historical_orthogonality_and_oracle_projection':empirical_oracle_targets(base,'thesis_duffing_v1',[1301,1302,1303,1304,1305],[11,23]),
      'statistical_disclaimer':'n=5 independent prospective draws. Exact two-sided paired sign-flip p cannot be smaller than 0.0625 when all 5 effects have same sign. Bootstrap CIs are descriptive; no trial-level p-values.'}
    out=ext/'thesis_phase13_analysis';out.mkdir(parents=True,exist_ok=True)
    (out/'PHASE13_ANALYSIS.json').write_text(json.dumps(report,indent=2))
    # group-aware, straightforward graphics; neutral matplotlib default colors
    plotframes=pd.concat([neworth,newhy,newform])
    fig,ax=plt.subplots(figsize=(10,4.5))
    models=['hybrid','hybrid_orth','correct_form']
    x=np.arange(3);width=.25
    for i,model in enumerate(models):
        vv=plotframes[plotframes.model==model]
        means=[vv[vv.split==s].groupby('dataset_seed').rmse_position.mean().mean() for s in SPLITS]
        ax.bar(x+(i-1)*width,means,width,label=model.replace('_',' '))
    ax.set_xticks(x,list(NAMES.values()));ax.set_ylabel('35-step position RMSE (lower is better)')
    ax.set_title('Frozen prospective Duffing comparison (5 data draws, 2 optimizers each)')
    ax.legend();fig.tight_layout();fig.savefig(out/'prospective_comparison.png',dpi=175);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.2))
    for model,df in [('hybrid',newhy),('hybrid_orth',neworth),('correct_form',newform)]:
        vals=df[df.split=='test'].groupby('dataset_seed').k_estimated.mean()
        ax.scatter(np.arange(len(vals)),vals.values,label=model.replace('_',' '),s=50)
    ax.axhline(1.1,ls='--',lw=1,label='true stiffness = 1.10')
    ax.set_xticks(range(5),['1401','1402','1403','1404','1405']);ax.set_ylabel('Fitted k')
    ax.set_xlabel('Independent generated dataset');ax.set_title('Predictions do not imply physical parameter recovery')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'stiffness_comparison.png',dpi=175);plt.close(fig)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');a=p.parse_args()
    r=run(Path(a.project_root));print(json.dumps(r['prospective_frozen_draws'],indent=2))
