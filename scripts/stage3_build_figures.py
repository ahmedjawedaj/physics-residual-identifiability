from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]/'external_bench/stuttgart_schema_proxy'
out=root/'figures';out.mkdir(parents=True,exist_ok=True)
r=json.loads((root/'replicated_dataset_summary.json').read_text())['results']
models=['physics','neural','hybrid']
fig,ax=plt.subplots(figsize=(9.4,5.2))
for i,m in enumerate(models):
    t=next(x for x in r if x['variant']==m and x['split']=='test')
    o=next(x for x in r if x['variant']==m and x['split']=='ood')
    xs=np.arange(3)
    ax.plot(xs,t['per_dataset_means'],marker='o',label=f'{m} | test')
    ax.plot(xs,o['per_dataset_means'],marker='s',linestyle='--',label=f'{m} | OOD')
ax.set_xticks([0,1,2],['dataset 20261114','dataset 1201','dataset 1202'])
ax.set_ylabel('20-step rollout RMSE (scalar output units)')
ax.set_title('Three independently generated scalar I/O datasets\n(LOCAL PROXY; NOT PUBLISHED STUTTGART DATA)')
ax.grid(alpha=.22);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
fig.savefig(out/'heldout_per_dataset.png',dpi=180);plt.close(fig)

# Reconstructed inference from saved actual checkpoint
with np.load(root/'runs/seed_11/heldout/test_hybrid.npz',allow_pickle=False) as z:
    pred=z['predictions'];truth=z['truth']
fig,ax=plt.subplots(figsize=(9,4))
ax.plot(range(pred.shape[1]),truth[0],label='Observed target',linewidth=2)
ax.plot(range(pred.shape[1]),pred[0],label='Saved hybrid prediction',linestyle='--')
ax.set_title('Scalar output rollout — saved checkpoint on held-out proxy trajectory')
ax.set_xlabel('Future time step');ax.set_ylabel('Measured output')
ax.legend();ax.grid(alpha=.2);fig.tight_layout()
fig.savefig(out/'hybrid_heldout_trace.png',dpi=180);plt.close(fig)
print(out)
