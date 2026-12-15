"""Summarize Stage 7 synthetic integration-test results, never official benchmark results."""
from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]/'external_bench/stage7_archive_fixture'
SEEDS=(11,22,33)
MODELS=['persistence','linear','physics','neural','hybrid']

def main():
    rows=[]
    for seed in SEEDS:
        p=BASE/'results'/f'seed{seed}'/'multiwindow_results.json'
        a=json.loads(p.read_text())
        assert a['source']=='TEST_FIXTURE_NOT_OFFICIAL'
        for model in MODELS:
            idrow=next(x for x in a['evaluation'] if x['split']=='test' and x['model']==model)
            ood=[x for x in a['evaluation'] if x['split'].startswith('ood_') and x['model']==model]
            assert len(ood)==10
            paired=json.loads((BASE/'results'/f'seed{seed}'/'stage7_paired_metrics.json').read_text())
            rows.append({'seed':seed,'model':model,'id_rmse':idrow['rmse_observed'],
                         'ood_macro_rmse':float(np.mean([x['rmse_observed'] for x in ood])),
                         'ood_range':[float(min(x['rmse_observed'] for x in ood)),float(max(x['rmse_observed'] for x in ood))],
                         'test_trajectories':idrow['trajectories'],'ood_groups':len(ood)})
    agg=[]
    for model in MODELS:
        rr=[r for r in rows if r['model']==model]
        agg.append({'model':model,**{k+'_mean':float(np.mean([v[k] for v in rr])) for k in ('id_rmse','ood_macro_rmse')},
                    **{k+'_sd_over_optimizer_seeds':float(np.std([v[k] for v in rr],ddof=1)) for k in ('id_rmse','ood_macro_rmse')}})
    out={'stage':'7','origin':'SYNTHETIC_ONLY','official_stuttgart_data_used':False,
         'source':'Local 4-mass published-equation simulation; sampled into Stuttgart-style CSV ZIP',
         'training_iterations_per_variant':160,'optimizer_seeds':list(SEEDS),
         'splits':{'train':100,'val':24,'test':24,'ood_groups':10,'ood_per_group':6,'time_points':160},
         'models':MODELS,'aggregation':'For each seed, RMSE over six prediction windows; macro-average across ten synthetic OOD partitions',
         'rows':rows,'summary':agg,
         'limitations':['Synthetic OOD groups are partitions across three source draws, not ten independent physical shift mechanisms.',
                        'Optimizer-seed dispersion is not an independent-dataset confidence interval.',
                        '160 updates are smoke-test budgets, not a tuned converged SOTA comparison.']}
    (BASE/'PHASE7_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    models=[r['model'] for r in agg]
    for ax,key,ttl in zip(axes,['id_rmse','ood_macro_rmse'],['Held-out test','Synthetic OOD partitions (macro)']):
        vals=[r[key+'_mean'] for r in agg];err=[r[key+'_sd_over_optimizer_seeds'] for r in agg]
        ax.bar(models,vals,yerr=err,capsize=3)
        ax.set_ylabel('Observed-output RMSE (lower is better)')
        ax.set_title(ttl)
        ax.tick_params(axis='x',labelrotation=20)
        ax.grid(axis='y',alpha=.18)
    fig.suptitle('Stage 7 integration benchmark — LOCAL SYNTHETIC FIXTURE, NOT OFFICIAL STUTTGART')
    fig.text(.5,.005,'Three optimizer seeds on one locally generated ID dataset; OOD groups are artificial partitions',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    fig.savefig(BASE/'stage7_fixture_comparison.png',dpi=180)
    plt.close(fig)
    print(json.dumps(agg,indent=2))

if __name__=='__main__':main()
