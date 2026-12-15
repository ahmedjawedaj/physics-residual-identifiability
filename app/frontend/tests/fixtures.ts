/** Small fake runs for logic tests. Shape follows lib/api.ts Run. */
export function makeRun(over: any = {}): any {
  const sha = (c: string) => c.repeat(64);
  const base: any = {
    run_id: "a".repeat(32), status: "completed", mode: "inference", regime: "R2", model_id: "R2-M2-s11",
    record_sha256: sha("1"),
    metrics: { position_rmse: 0.01, velocity_rmse: 0.02, joint_rmse: 0.015, final_position_rmse: 0.03, energy_drift_reference: 0, energy_drift_predicted: 0, fitted_k: 1, reference_parity_max_abs: 1e-9 },
    trajectory: {
      time: [0, 0.1, 0.2],
      reference: { position: [[0, 1], [0.1, 1.1], [0.2, 1.2]], velocity: [[0, 0], [1, 1], [2, 2]] },
      prediction: { position: [[0, 1], [0.1, 1.1], [0.2, 1.2]], velocity: [[0, 0], [1, 1], [2, 2]] },
      forces: { known: [[1, 2], [3, 4], [0, 0]], learned: [[0, 0], [1, 4], [0, 0]] }, edges: [[0, 1], [1, 2]],
    },
    events: [], metadata: { checkpoint_sha256: sha("c"), dataset_sha256: sha("d"), split: "test", sample_index: 0 },
    verification: { checkpoint_matches_frozen_manifest: true, expected_checkpoint_sha256: sha("c"), checkpoint_manifest_sha256: sha("e"), dataset_state_matches_frozen_manifest: true, expected_state_sha256: sha("f"), reference_parity_max_abs: 1e-9 },
  };
  return { ...base, ...over, metrics: { ...base.metrics, ...(over.metrics ?? {}) }, metadata: { ...base.metadata, ...(over.metadata ?? {}) }, trajectory: { ...base.trajectory, ...(over.trajectory ?? {}) } };
}
