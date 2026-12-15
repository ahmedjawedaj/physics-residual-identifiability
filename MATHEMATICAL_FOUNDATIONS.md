# Mathematical foundations and examiner-proof statements (Cycle 8)

**Status:** Audited formulas + numerical checks. This note does not claim new theorems. All analyses refer to generalized scalar coordinates on a graph, not spatial 3-D springs.

## Definition

Oriented edges `(i,j)` use `d=q_j-q_i`, `w=v_j-v_i`. A unit-mass node feels `+F` at i and `-F` at j. The true edge force is `F(d,w)=k d+c w+beta d^3+delta_k d`. A learned model represents it as `F_hat = k_hat d + g_theta(d,w)`. A pure physics-only model uses `g=0`. The residual network constructs `g_theta=d*A_theta(d²,w²)+w*B_theta(d²,w²)`, giving exact odd edge forces and node-permutation equivariance.

## Proposition 1: Exact gauge / structural non-identifiability

Let the residual family contain the function `d -> alpha*d`. For any feasible `Delta`, choose `k' = k_hat + Delta` and `g'(d,w)=g_theta(d,w)-Delta*d`. Thus `k'd+g'(d,w)=k_hat*d+g_theta(d,w)` at every state. Given the same integrator and initial state, vector fields and exact trajectories are unchanged. In the implemented M2 network, change the softplus-encoded `k` and subtract `Delta` from the first final-layer output bias (the coefficient of `d`). Cycle 7 ran this transformation on four checkpoints and verified differences only at float32 rounding. Consequently no observational data can uniquely identify the unrestricted model's `k` without additional restrictions/measurements. This is not an optimizer failure.

A penalty or constrained function class can **select** one decomposition; that is not the same as recovering an objectively identifiable physical constant. At `k+delta_k` (R3) the very data-generating world admits two named coefficients with identical total force; the separate coefficients are not identifiable.

## Proposition 2: Population-dependent projection

For a distribution P of edge states, choose a scalar slope minimizing `E_P[(F(d,w)-a*d)^2]`. Provided `E_P[d²]>0`, differentiate to obtain:

`a_proj(P) = E_P[d F]/E_P[d²] = k+delta_k + c E_P[d w]/E_P[d²] + beta E_P[d^4]/E_P[d²]`.

This coefficient is a distribution-specific *projection*, not necessarily the assigned physical `k`. In R2, `a_proj(P)=k+beta E[d^4]/E[d²]`, so increasing excitation generally raises the projected slope for beta>0. In R1, `a_proj(P)=k+c E[d w]/E[d²]`; the sign depends on sampled trajectory endpoints, damping and window sampling. At continuous time, `integral_0^T d(t) w(t) dt=[d(T)^2-d(0)^2]/2` for `w=dot d`. This boundary identity is not a guarantee that every discretized or pooled M4 projection equals the global oracle projection.

## R3 impossibility

When `delta_k*d` is physically indistinguishable from the ordinary spring term, only `k_total=k+delta_k` can be recovered. Comparing fitted k against the assigned k=1.0 in R3 would be an invalid identifiability metric.

## What M4 actually does

`GraphDynamics.penalty` for M4 computes, for each training window, `[(sum_edge,time d*g)/(sum_edge,time d²+epsilon)]²` and averages over windows. It encourages a **per-window** orthogonality condition. This is not the same as the global population force projection above, nor a faithful implementation of the 2025 projection method or 2026 orthogonal-by-construction system-identification parameterization. It is labeled an adaptation throughout the experiments.

## Mechanistic oracle limitations

O1 uses the correct symbolic set of terms (R0 k; R1 k,c; R2 k,beta; R3 k_total). The numerical values are estimated from observable positions/velocities via a fourth-order finite difference of velocity and bounded least squares at graph nodes. This is a *privileged model-class oracle*, not a model given the true coefficient values. B5 includes all k,c,beta terms without regime-specific feature selection and is also a strong prior: neither can discover entirely unknown functional laws outside the chosen basis.

The earlier O1-v1 used a two-point central derivative and was found biased by truncation error. Its raw results are preserved as exploratory. O1-v2 uses a five-point derivative and is reported separately, with new test evidence. No existing data or checkpoint was modified.

## Independent physics checks

- Graph force conservation and R0/R2 energy checks are retained from earlier cycles.
- Exact eigenmode solution for R0/R3 and exact block-matrix exponential for R1 match the DOP853 integration within tight numerical tolerances in `tests/test_analytical.py`.
- Independent incidence-form dynamics and both DOP853 and Radau were checked in `tests/test_rigorous.py`.
- Exudyn is **not** installed or run in this session, so no independent Exudyn-engine validation is claimed.

## Units and reporting

The synthetic system uses nondimensional unit mass, spring scale and time; we nevertheless report q and v error **separately**, and never use an unqualified mixed-units RMSE as the primary outcome. The fixed-step RK4 learner has `dt=0.05`; the reference is adaptive DOP853. Both integration error and model error are recognized sources of rollout discrepancy.
