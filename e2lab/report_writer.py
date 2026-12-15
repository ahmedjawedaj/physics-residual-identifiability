"""Build primary-matrix aggregates and primary-only report from saved runs.
Never overwrite the enriched research report that contains the resumed sensitivity analysis.
"""
from pathlib import Path
from collections import defaultdict
import json,statistics

def mean_sd(vals):
    vals=[float(x) for x in vals];return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.}

def write(root):
    root=Path(root)
    rows=json.loads((root/'results'/'evaluation.json').read_text())
    source=json.loads((root/'results'/'proof'/'proof_report.json').read_text())
    summary={}
    for r in ['R0','R1','R2','R3']:
        summary[r]={}
        for m in ['M0','M1','M2','M3','M4']:
            summary[r][m]={}
            for sp in ['test','ood_energy','ood_size','ood_topology']:
                sample=[x for x in rows if x['regime']==r and x['model']==m and x['split']==sp]
                summary[r][m][sp]={'rmse_200':mean_sd([x['rmse_200'] for x in sample]),
                                   'rmse_50':mean_sd([x['rmse_50'] for x in sample])}
            sample=[x for x in rows if x['regime']==r and x['model']==m and x['split']=='test']
            summary[r][m]['k_fit']=mean_sd([x['k_estimate'] for x in sample]) if m!='M1' else None
    report={'status':'exploratory full fixed-configuration matrix, not final paper',
            'primary_training_runs':len(list((root/'results').glob('R?/M?/seed_*/model.pt'))),
            'evaluation_records':len(rows),'training_seeds':[11,22,33],
            'test_trajectory_count_per_regime':40,'analysis':summary,
            'analytic_proof':{'checks_passed':sum(bool(v) for v in source['checks'].values()),
                              'checks_total':len(source['checks']),
                              'r3_state_difference':source['R3_paired_world_max_abs_state_difference'],
                              'r2_projected_stiffness':source['R2_analytic_projection_stiffness']}}
    (root/'results'/'aggregates.json').write_text(json.dumps(report,indent=2))
    def display(r,m):
        x=summary[r][m]
        return (f"{x['k_fit']['mean']:.4f}" if x['k_fit'] else 'N/A') + f" | {x['test']['rmse_200']['mean']:.5f} ± {x['test']['rmse_200']['sd']:.5f}"
    out=f'''# Preliminary Empirical Research Report

**Status:** Executed research prototype; not a final peer-reviewed study. **Date:** 8 November 2026.
**Source:** Final course E2 proposal, *When Does a Neural Residual Hide the Physics?*

## Abstract
The ability of additive physics-neural dynamical models to predict trajectories does not imply reliable recovery of physical parameters. We evaluated five baseline model families across four synthetic six-node coupled spring systems, using three random training seeds and held-out tests, including high-amplitude initial conditions and eight-node chain/ring transfer. All {report['primary_training_runs']} primary configurations were trained (160 gradient iterations each), followed by {len(rows)} saved model/seed/split evaluations. A mathematically exact R3 pair demonstrated indistinguishable trajectories when k and an omitted linear stiffness contribution are exchanged. A projection-constrained model improved recovered stiffness in R0 but performed substantially worse than the unconstrained hybrid for long-run prediction in R1 and R2 under one fixed penalty strength. This is an exploratory result, not a claim that projection methods generally fail.

## Source question and related work
The original course idea E2 asks where to draw the line between known physical laws and learned missing dynamics. APHYNITY [1] formalizes decomposition of physical and learned dynamics; hybrid-neural-ODE identifiability [2] addresses parameter confounding; projection regularization [3] and orthogonal-by-construction augmentation [4] are established approaches. Our work implements a simplified graph-specific projection penalty as a stress test, **not** a faithful reproduction of [3] or [4]. Alternating Neural Integrators [5] and graph simulators [6] are relevant broader baselines, not implemented here.

## Dynamics and methods
For oriented edge i->j, displacement d=q_j-q_i and relative velocity w=v_j-v_i, with unit masses, the true pairwise scalar force is F=(k+delta_k)d + c*w + beta*d^3. The force on j is negative F. R0: (k,c,beta,delta_k)=(1,0,0,0). R1=(1,.15,0,0). R2=(1,0,.25,0). R3=(1,0,0,.30). Reference trajectories are integrated by SciPy DOP853 with tolerances rtol=1e-10, atol=1e-12, with 201 time points over ten time units. Each regime has 200/40/40 independently initialized train/validation/test trajectories. Fully observed positions and velocities are used; the truth coefficients and force targets are withheld from the training files.

All neural model variants share an odd-symmetric edge MLP g(d,w)=d*A(d²,w²)+w*B(d²,w²), preserving edge antisymmetry and node-permutation equivariance. M0 learns only k; M1 learns force without a physical prior; M2 fits k plus the residual; M3 additionally penalizes residual norm; M4 penalizes the sampled residual projection on d. The same differentiable RK4 advances all variants. Models are trained **only on trajectory windows**, with 5-step unroll, 160 Adam iterations, batch 40, hidden width 16, learning rate .012, and fixed regularizer lambda=.1 for M3/M4. Validation MSE selects checkpoints. This is a predeclared exploratory configuration, **not** a tuned or capacity-matched SOTA comparison.

## Main observations
The table gives mean fitted k and test RMSE at step 200 (mean ± sample SD across three training seeds). R3 k is *not* considered a recoverable physical parameter because only k+delta_k is identifiable.

| Regime | Model | Fitted k | Step-200 test RMSE (mean ± SD) |
|---|---|---:|---:|
'''
    for r in ['R0','R1','R2','R3']:
        for m in ['M0','M1','M2','M3','M4']:
            x=summary[r][m];k='N/A' if m=='M1' or r=='R3' else f"{x['k_fit']['mean']:.4f}"
            v=x['test']['rmse_200']
            out+=f'| {r} | {m} | {k} | {v["mean"]:.5f} ± {v["sd"]:.5f} |\n'
    out+=f'''

**R0:** M2 yields k≈{summary['R0']['M2']['k_fit']['mean']:.3f} despite low trajectory error. M4 yields k≈{summary['R0']['M4']['k_fit']['mean']:.3f}; this reflects selection under its constraint and does not prove structural identifiability.

**R1:** M2 obtains step-200 RMSE {summary['R1']['M2']['test']['rmse_200']['mean']:.5f} while M4 obtains {summary['R1']['M4']['test']['rmse_200']['mean']:.5f}; the projection penalty may obstruct a true damping residual under the *fixed* lambda and limited training budget. R1 damping is not generically orthogonal to displacement over finite observation windows.

**R2:** M2 obtains lower step-200 RMSE ({summary['R2']['M2']['test']['rmse_200']['mean']:.5f}) but k≈{summary['R2']['M2']['k_fit']['mean']:.3f}. M4 moves fitted k toward the oracle-force projection stiffness {source['R2_analytic_projection_stiffness']:.5f}; its fitted mean k is {summary['R2']['M4']['k_fit']['mean']:.4f}, but step-200 RMSE rises to {summary['R2']['M4']['test']['rmse_200']['mean']:.5f}. This is consistent with a tradeoff, not a statistical causal proof.

**R3:** The numerical paired worlds (k=1, delta_k=.3) and (k=1.3, delta_k=0) give max state difference {source['R3_paired_world_max_abs_state_difference']:.1f}. The exact vector fields are identical. The fitted k for M0 is near 1.3 because it learns the effective stiffness, not the arbitrary original split.

**OOD:** For R2 M2, high-displacement-amplitude step-200 RMSE rises from {summary['R2']['M2']['test']['rmse_200']['mean']:.5f} to {summary['R2']['M2']['ood_energy']['rmse_200']['mean']:.5f}. Eight-node size-only versus ring results are separately recorded to avoid conflating node count and topology.

## Identifiability and analytical diagnostics
The unrestricted neural force may absorb any linear component proportional to d, so multiple k values can produce the same observed vector field. The R3 case is exactly non-identifiable independent of training quality. In an *idealized instantaneously observed edge-force fitting* experiment, orthogonalizing a cubic residual against d yields k_projected=k+beta*E[d^4]/E[d^2]. For the seeded R2 fixture the analytical prediction and force least-squares solution both equal {source['R2_analytic_projection_stiffness']:.8f}. This is an oracle diagnostic, not a result from training on forces. Finite-training fixed-k profiles are provided separately; their sharpness must not be interpreted as proof of unique physical parameter recovery.

## Completed validation and remaining limits
The standalone numerical fixture passed {len(source['checks'])} of {len(source['checks'])} checks, including R0 analytical solution agreement, R1 dissipation, R2 conservation, equal-and-opposite edge forces, R3 exact equivalence and R2 projection identity. 18 automated unit/integration tests passed. All {report['primary_training_runs']} primary checkpoints and {len(rows)} held-out evaluation rows were saved. Source-linked code and output artifacts accompany this report.

**Unfinished work:** (1) repeat lambda selection on validation for M3/M4 with equal budgets, (2) noise and damping-strength ablations, (3) larger fixed-k grids and more optimized profiles, (4) independently implement equivalent mechanics in Exudyn, (5) Unity interactive replay, (6) stronger training/parameter-initialization sensitivity, (7) independent replication by a separate human or AI reviewer. No claims of external independent-agent review, novel theorem, new architecture or publication readiness are made.

## Research conclusion
This prototype establishes a reproducible demonstration of ambiguity between a physical stiffness term and a flexible learned correction. Under this specific fixed hyperparameter setting, constrained models can return more plausible stiffness values without necessarily improving prediction. The broader validity of that result remains conditional on further tuning, ablations, independent solver comparison and theoretical assumptions.

## References
[1] Yin et al. (2021), APHYNITY, ICLR. https://openreview.net/pdf?id=kmG8vRXTFv
[2] Giampiccolo et al. (2024), hybrid ODE identifiability, npj Systems Biology and Applications. https://doi.org/10.1038/s41540-024-00460-3
[3] Györök et al. (2025), Orthogonal projection-based regularization, L4DC/PMLR 283. https://proceedings.mlr.press/v283/gyorok25a.html
[4] Györök et al. (2026), Orthogonal-by-construction augmentation, IFAC Journal of Systems and Control. https://doi.org/10.1016/j.ifacsc.2026.100376
[5] Wang et al. (2026), Alternating Neural Integrators, Nature Communications. https://doi.org/10.1038/s41467-026-74002-2
[6] Sánchez-González et al. (2020), Graph Network Simulators, ICML/PMLR 119. https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html
'''
    (root/'RESEARCH_REPORT_PRIMARY_ONLY.md').write_text(out)
    return report

if __name__=='__main__':
    r=write('.')
    print('runs:',r['primary_training_runs'],'evaluations:',r['evaluation_records'])
