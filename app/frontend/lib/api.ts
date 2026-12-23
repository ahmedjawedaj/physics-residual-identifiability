export type Model = { id:string; regime:string; variant:string; seed:number; checkpoint_sha256:string; matches_frozen_manifest?:boolean; fitted_k:number|null; best_val_mse:number|null };
export type Regime = {id:string;label:string;physics?:{k:number;c:number;beta:number;delta_k:number}};
export type RunEvent = {sequence:number;timestamp:string;level:string;stage:string;code:string;message:string};
export type Run = {run_id:string;status:string;mode:string;regime:string;model_id:string;metrics:{position_rmse:number;velocity_rmse:number;joint_rmse:number;final_position_rmse:number;energy_drift_reference:number;energy_drift_predicted:number;fitted_k:number|null;reference_parity_max_abs?:number};trajectory:{time:number[];reference:{position:number[][];velocity:number[][]};prediction:{position:number[][];velocity:number[][]};forces:{known:number[][];learned:number[][]};edges:number[][]};events:RunEvent[];metadata:{checkpoint_sha256:string;dataset_sha256:string;split:string;sample_index:number;family?:string;draw?:number;setting?:"base"|"tuned";iterations?:number;k_lr_mult?:number;[key:string]:unknown};execution?:string;request?:{regime:string;model_id:string;split:string;sample_index:number;horizon:number};record_sha256?:string;provenance?:{prediction:{kind:string;model_id:string;checkpoint_sha256:string;integrator:string;torch:string};reference:{kind:string;solver:string;note:string};forces:{layout:string;known:string;learned:string}};verification?:{checkpoint_matches_frozen_manifest:boolean;expected_checkpoint_sha256:string;checkpoint_manifest_sha256:string;dataset_state_matches_frozen_manifest:boolean;expected_state_sha256:string;reference_parity_max_abs:number};reproduce?:{method:string;path:string;body:Record<string,unknown>;curl:string}};
export type VerifyReport = {run_id:string;status:"verified"|"failed";sealed:boolean;max_abs_trajectory_difference?:number;checks:{name:string;ok:boolean;detail:string}[];note?:string};
export type OriginalStudy = {regime:string;split:string;n_trajectories_per_row:number;metric:string;models:{model:string;seeds:{seed:number;k_estimate:number|null;q_rmse_50:number;q_rmse_200:number}[];mean_q_rmse_50:number;mean_q_rmse_200:number;mean_k_estimate:number|null}[];generator:{linear_k:number;effective_linear_k:number;damping_c:number;cubic_beta:number;delta_k:number;projected_stiffness:number|null};interpretation:string;scope:string;provenance:{evaluation_sha256:string;frozen_manifest_evaluation_sha256:string;status:string}};
export type ResearchStudy = {id:string;title:string;source_label:string;independent_draws:number;trained_checkpoints:number;evaluation_records:number;primary:{condition:string;metric:string;means:Record<string,number>;wins:{label:string;count:number;total:number};p_value:number|null};limitations:string[];provenance:{protocol_sha256:string;analysis_sha256:string;evidence_manifest_sha256:string|null;evidence_status:string};conditions?:Record<string,{means:Record<string,number>;wins?:{label:string;count:number;total:number};p_value?:number|null;paired_differences?:number[]}>};
const BASE = (process.env.NEXT_PUBLIC_API_BASE_URL || "").replace(/\/$/,"");
export async function request<T>(path:string, init?:RequestInit):Promise<T> {
  let response:Response;
  try {response=await fetch(`${BASE}${path}`,{...init,headers:{"Content-Type":"application/json",...init?.headers},cache:"no-store"});}
  catch {throw new Error(`Could not reach the physics API${BASE?` at ${BASE}`:""}. Start the backend, then retry.`);}
  if(!response.ok){let detail="";try{const body=await response.json();detail=typeof body.detail==="string"?body.detail:JSON.stringify(body.detail||body);}catch{}throw new Error(`API ${response.status}${detail?`: ${detail}`:""}`);}
  return response.json() as Promise<T>;
}
export const getRegimes=()=>request<{regimes:Regime[]}>("/api/regimes");
export const getModels=()=>request<{models:Model[]}>("/api/models");
export const createRun=(input:{regime:string;model_id:string;split:string;sample_index:number;horizon:number})=>request<Run>("/api/runs",{method:"POST",body:JSON.stringify(input)});
export const getRun=(id:string)=>request<Run>(`/api/runs/${encodeURIComponent(id)}`);
export const getResearchStudies=()=>request<{studies:ResearchStudy[]}>('/api/research/studies');
export const getResearchStudy=(id:string)=>request<ResearchStudy>(`/api/research/studies/${encodeURIComponent(id)}`);
export const artifactUrl=(id:string)=>`${BASE}/api/runs/${encodeURIComponent(id)}/artifacts`;

export const verifyRun=(id:string)=>request<VerifyReport>(`/api/runs/${encodeURIComponent(id)}/verify`);
export const bundleUrl=(id:string)=>`${BASE}/api/runs/${encodeURIComponent(id)}/bundle`;
export const getOriginalStudy=(regime:string)=>request<OriginalStudy>(`/api/research/original/${encodeURIComponent(regime)}`);
export type Health = { status: string; problems: string[]; service_version: string; models_available: number; gauge_models_available?: number; frozen_checkpoints: number; runs_dir_writable: boolean };
export const getHealth = (signal?: AbortSignal) => request<Health>("/api/health", { signal });

export type Phase21Row = { metric: string; regime: string; first: string; second: string; mean_first: number; mean_second: number; mean_difference: number; first_lower_in_draws: number; of_draws: number; p_raw: number; p_holm: number; "reject_at_0.05": boolean; per_draw_difference: number[] };
export type Phase21 = { id: string; scope: string; primary: Phase21Row[]; primary_rejections: number; sensitivity_rejections: number; iteration_ablation: Record<string, unknown>; failed_jobs: number; limitations: string[]; provenance: { analysis_sha256: string; protocol_sha256: string; status: string } };
export type OfficialSummary = { stuttgart: { source: string; id_test: Record<string, number>; ood_macro_mean: Record<string, number>; rank_id: string[]; rank_ood_macro: string[]; claim_limits: string; sha256: string; review_status: string }; nri: { source: string; caveat: string; variants: Record<string, Record<string, { mean: number; sd_over_seeds: number; n: number }>> } };
export type D1Summary = { id: string; checks: Record<string, unknown> } & Record<string, unknown>;
export type RegistryRow = { run_id: string; created_at: string; regime: string; model_id: string; split: string | null; sample_index: number | null; horizon: number | null; status: string; record_sha256: string | null; position_rmse: number | null; fitted_k: number | null; seed: number | null };
export type RegistryPage = { runs: RegistryRow[]; next_cursor: string | null; total: number };
export type RegistryIntegrity = Record<string, unknown>;
export const getPhase21 = () => request<Phase21>("/api/research/phase21");
export const getOfficial = () => request<OfficialSummary>("/api/research/official");
export const getD1 = () => request<D1Summary>("/api/research/d1");
export const getRegistry = (q: { regime?: string; model_id?: string; status?: string; limit?: number; cursor?: string } = {}) => {
  const p = new URLSearchParams();
  Object.entries(q).forEach(([k, v]) => { if (v !== undefined && v !== "") p.set(k, String(v)); });
  const s = p.toString();
  return request<RegistryPage>(`/api/registry/runs${s ? `?${s}` : ""}`);
};
export const getRegistryIntegrity = () => request<RegistryIntegrity>("/api/registry/integrity");
export type RegistryRebuild = { indexed: number; by_status: Record<string, number>; unreadable_files: string[] };
export const rebuildRegistry = () => request<RegistryRebuild>("/api/registry/rebuild", { method: "POST" });
export const streamUrl = () => `${BASE}/api/runs/stream`;

export type P22Test = { test: string; mean_difference: number; first_lower_in_draws: number; of_draws: number; p_raw: number; p_holm: number; result: string };
export type P22Cell = { setting: "base" | "tuned"; regime: "R1" | "R2"; method: string; k_init: number; n_draws: number; fitted_k: number; k_eff: number; residual_slope: number; hidden_stiffness_index: number; projected_residual_slope: number; data_weighted_hidden_stiffness_index: number; residual_force_share: number; rmse50: number };
export type Phase22 = {
  id: string; scope: string;
  confirmatory: { FB_init_dependence: P22Test[]; FC_data_efficiency: P22Test[]; FE_gauge_fix: P22Test[]; FD_knockout_phase21: P22Test[]; fitted_k_by_k_init: Record<string, Record<string, number>> };
  exploratory: { status: string; K_slopes_and_forecast: P22Test[]; S_seed_stability: P22Test[]; G_m5_optimisation: P22Test[]; H_tiny_data: P22Test[]; N_noise: P22Test[]; Z_controls_R0_R3: P22Test[]; F_fresh_seeds: P22Test[]; L_dose_response: Record<string, { mean_slope_fitted_k_on_k_init: number; mean_abs_keff_error: number; mean_log_rmse50: number }>; P_penalty_sweep: Record<string, { mean_slope_fitted_k_on_k_init: number; mean_log_rmse50: number }>; n_tests: number };
  lab_means: P22Cell[]; limitations: string[];
  provenance: { analysis_sha256: string; analysis_ext_sha256: string; gauge_lab_sha256: string; protocol_sha256: string; amendment_a1_sha256: string; amendment_a2_sha256: string; amendment_a3_sha256: string; status: string };
};
export type P22Lab = { setting: string; regime: string; method: string; k_init: number; n_draws: number; truth_k: number; knockout_scales: number[]; knockout_metric: string; geometric_mean_knockout_rmse50: number[]; means: Omit<P22Cell, "setting" | "regime" | "method" | "k_init" | "n_draws">; per_draw: { draw: number; fitted_k: number; k_eff: number; residual_slope: number; hidden_stiffness_index: number; rmse50: number; knockout_rmse50: Record<string, number> }[]; hidden_stiffness_index: string; provenance: { gauge_lab_sha256: string } };
export const getPhase22 = () => request<Phase22>("/api/research/phase22");
export const getPhase22Lab = (q: { setting: string; regime: string; method: string; k_init: number }) =>
  request<P22Lab>(`/api/research/phase22/lab?${new URLSearchParams({ setting: q.setting, regime: q.regime, method: q.method, k_init: String(q.k_init) })}`);

export type TaRegime = {
  fixed_penalty: Record<string, { mean_validation_mse: number; mean_stiffness_error: number; geomean_q_rmse_50_test: number }>;
  m0_mean_stiffness_error: number; m0_geomean_q_rmse_50_test: number;
  selected_by_validation_counts: Record<string, number>; selected_by_test_counts_for_contrast: Record<string, number>;
  validation_selected_mean_stiffness_error: number; validation_selected_stiffness_wrong_runs: number;
  validation_selected_beats_m0_seeds_of_5: Record<string, number>;
  all_trained_runs_stiffness_wrong: number; all_trained_runs_total: number; all_trained_runs_wrong_and_beat_m0_by_split: Record<string, number>;
};
export type TaScaledRegime = {
  selected_by_validation_counts: Record<string, number>; validation_selected_mean_stiffness_error: number;
  validation_selected_stiffness_wrong_runs: number; validation_selected_beats_m0_seeds_of_5: Record<string, number>;
  all_trained_runs_stiffness_wrong: number; all_trained_runs_total: number;
};
export type TaScaled = { id: string; setup: { iterations: number; hidden: number; n_train: number }; seeds: number[]; lambdas: number[]; protocol_sha256: string; regimes: Record<string, TaScaledRegime> };
export type TaValidation = {
  id: string; scope: string; seeds: number[]; lambdas: number[]; selection_rule: string; wrong_threshold: number;
  regimes: Record<string, TaRegime>; limitations: string[]; scaled?: TaScaled | null;
  provenance: { analysis_sha256: string; protocol_sha256: string; status: string };
};
export const getTaValidation = () => request<TaValidation>("/api/research/ta-validation");

export type AuditRow = { id: string; regime: string; variant: string; seed: number; reported_k: number | null; residual_slope: number; k_eff: number; tangent_stiffness: number;
  reported_error: number | null; effective_error: number; hidden_stiffness_index: number | null; flagged: boolean; reported_wrong: boolean | null; effective_wrong: boolean; matches_frozen_manifest: boolean };
export type AuditSummary = { models: number; hybrids_with_k_and_residual: number; flagged: number; reported_wrong: number; effective_wrong: number; true_flags: number; false_flags: number; missed: number; clear: number; flag_threshold: number; wrong_threshold: number };
export type Audit = { method: string; scoring: string; manifest_sha256: string; rows: AuditRow[]; summary: AuditSummary };
export type StreamPoint = { index: number; split: string; trajectory: number; one_step_rmse: number; physics_only_rmse: number | null; residual_share: number; forecast_rmse_50: number; z: number; alarm: boolean };
export type StreamSummary = { healthy_count: number; shifted_count: number; false_alarms: number; detections: number; first_alarm_after_shift: number | null; healthy_forecast_rmse_50: number; shifted_forecast_rmse_50: number;
  healthy_one_step: number; shifted_one_step: number; z_forecast_spearman: number | null; shifted_residual_share: number; healthy_residual_share: number };
export type Stream = { model_id: string; regime: string; shift_split: string; baseline: { split: string; log10_mean: number; log10_sd: number; alarm_z: number; limit_one_step_rmse: number; trajectories: number };
  points: StreamPoint[]; summary: StreamSummary; note: string; compute_ms: number };
export type TelemetryRoute = { method: string; route: string; count: number; errors: number; p50_ms: number | null; p95_ms: number | null; max_ms: number | null };
export type Telemetry = { started_at: string; uptime_s: number; total_requests: number; server_errors: number; error_rate: number; routes: TelemetryRoute[]; recent: { ms: number; route: string; status: number }[]; scope: string };
export const getMonitorAudit = () => request<Audit>("/api/monitor/audit");
export const getMonitorStream = (q: { model_id: string; shift_split: string; n: number }) =>
  request<Stream>(`/api/monitor/stream?${new URLSearchParams({ model_id: q.model_id, shift_split: q.shift_split, n: String(q.n) })}`);
export const getMonitorTelemetry = () => request<Telemetry>("/api/monitor/telemetry");

export type GaugeModel = { id: string; regime: string; variant: string; setting: "base" | "tuned"; draw: number; seed: number; k_init: number; n_train: number; iterations: number; penalty: number; k_lr_mult: number;
  fitted_k: number; k_eff: number; residual_slope: number; best_val_mse: number; test_position_rmse_50: number; checkpoint_sha256: string };
export type GaugeCatalog = { id: string; note: string; selection_rule: string; settings: Record<string, string>; manifest_sha256: string; models: GaugeModel[] };
export type GaugeGroup = { setting: "base" | "tuned"; regime: string; variant: string; models: number; mean_reported_k: number; mean_residual_slope: number; mean_k_eff: number; tangent_stiffness: number;
  reported_wrong: number; effective_wrong: number; flagged: number; geomean_test_position_rmse_50: number };
export type GaugeAuditRow = AuditRow & { draw: number; setting: "base" | "tuned"; test_position_rmse_50: number };
export type GaugeAudit = { method: string; scoring: string; blind_spot: string; fresh_seed_error_ratio: Record<string, number>; note: string; settings: Record<string, string>; manifest_sha256: string; rows: GaugeAuditRow[]; summary: AuditSummary; groups: GaugeGroup[] };
export const getGaugeModels = () => request<GaugeCatalog>("/api/gauge/models");
export const getGaugeAudit = () => request<GaugeAudit>("/api/gauge/audit");
