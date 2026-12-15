"""Scientific-only, oracle-state energy and acceleration diagnostics.

Uses true generated physical coefficients solely AFTER training. Not a training
loss or a deployable uncertainty estimator. Forced/damped systems DO NOT
conserve energy; we check the power balance dE/dt = u v - c v^2.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .duffing import DuffingModel,Settings,read,sha
from .orthogonal_baseline import load_projected


def energy(x,v,k,beta):
    return 0.5*v*v+0.5*k*x*x+0.25*beta*x**4


def true_acceleration(x,v,u,k,c,beta):
    return u-k*x-c*v-beta*x**3


def power_balance_residual(x,v,u,predicted_acceleration,k,c,beta):
    """Difference between model's predicted energy rate and expected energy rate.
    dE/dt = v*(a_model +k*x+beta*x^3), expected u*v-c*v^2.
    """
    model_rate=v*(predicted_acceleration+k*x+beta*x**3)
    expected_rate=u*v-c*v*v
    return model_rate-expected_rate


def check_checkpoint(data,ckdir,kind,seed):
    datam=json.loads((data/'manifest.json').read_text())
    file=ckdir/f'{kind}_seed{seed}.pt';meta=json.loads((ckdir/f'{kind}_seed{seed}.json').read_text())
    if sha(file)!=meta['sha256']:raise ValueError('checkpoint bytes mismatch')
    for split in ('train','val'):
        if sha(data/f'{split}.npz')!=datam['files'][f'{split}.npz']:
            raise ValueError('data checksum mismatch')
        if meta['config'][f'{split}_sha']!=datam['files'][f'{split}.npz']:
            raise ValueError('checkpoint belongs to another dataset')
    ck=torch.load(file,map_location='cpu',weights_only=True)
    model=DuffingModel(kind,ck['width']).eval();model.load_state_dict(ck['weights'])
    return model


def run(root:Path,draws=(1301,1302,1303,1304,1305),seeds=(11,23)):
    root=Path(root);rows=[]
    torch.set_num_threads(1)
    for draw in draws:
        data=root/'external_bench'/'thesis_duffing_v1'/'datasets'/str(draw)
        manifest=json.loads((data/'manifest.json').read_text())
        s=Settings(**manifest['config']['settings'])
        for seed in seeds:
            for kind in ('physics','neural','hybrid','correct_form','hybrid_orth'):
                if kind=='hybrid_orth':
                    model=load_projected(data,root/'external_bench'/'thesis_orth_v1'/'checkpoints'/str(draw),seed)
                else:
                    ck_parent='thesis_duffing_v1' if draw in (1301,1302) else 'thesis_duffing_confirm'
                    model=check_checkpoint(data,root/'external_bench'/ck_parent/'checkpoints'/str(draw),kind,seed)
                for split in ('test','ood_excitation','ood_parameters'):
                    if sha(data/f'{split}.npz')!=manifest['files'][f'{split}.npz']:
                        raise ValueError('test changed since generation')
                    _,u,_,ref=read(data,split)
                    k,c,beta=(s.k*1.35,s.c*1.7,s.beta*1.4) if split=='ood_parameters' else (s.k,s.c,s.beta)
                    flat=torch.from_numpy(ref.reshape(-1,2))
                    forces=torch.from_numpy(u.reshape(-1))
                    with torch.no_grad():
                        a=model.accel(flat,forces).numpy()
                    x,v=ref[:,:,0].reshape(-1),ref[:,:,1].reshape(-1)
                    residual=a-true_acceleration(x,v,u.reshape(-1),k,c,beta)
                    power=power_balance_residual(x,v,u.reshape(-1),a,k,c,beta)
                    rows.append({'model':kind,'split':split,'dataset_seed':draw,'optimizer_seed':seed,
                        'oracle_state_diagnostic':True,'not_for_training':True,
                        'acceleration_rmse':float(np.sqrt(np.mean(residual**2))),
                        'energy_power_defect_rmse':float(np.sqrt(np.mean(power**2))),
                        'energy_power_defect_abs_mean':float(np.mean(np.abs(power)))})
        print(f'energy audit completed dataset {draw}',flush=True)
    out=root/'external_bench'/'thesis_energy_v1';out.mkdir(parents=True,exist_ok=True)
    (out/'ALL_RESULTS.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');a=p.parse_args()
    run(Path(a.project_root))
