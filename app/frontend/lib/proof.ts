/** Guided R0 to R3 proof mode. Every sentence is built from stored numbers, so nothing can claim more than the data shows. */
import type { OriginalStudy, Phase21Row } from "./api";

export const MODEL_ROLES: Record<string, string> = {
  M0: "known spring only, stiffness fitted",
  M1: "network only, no spring term",
  M2: "known spring plus learned residual",
  M3: "M2 with a residual magnitude penalty",
  M4: "M2 with the projection penalty",
};

export type RegimePhysics = { k: number; c: number; beta: number; delta_k: number };
export type Observation = { model: string; role: string; rmse50: number; rmse200: number; fittedK: number | null; kGap: number | null };
export type TestLine = { text: string; rejected: boolean; pHolm: number; lowerCount: number; draws: number };
export type ProofStep = {
  regime: string; title: string; mismatch: string; observations: Observation[]; best: string; lessons: string[];
  tests: TestLine[]; caveats: string[];
};

export function mismatchText(p: RegimePhysics): string {
  const parts: string[] = [];
  if (p.c > 0) parts.push(`damping c = ${p.c}, which the known spring term does not contain`);
  if (p.beta > 0) parts.push(`a cubic stiffening term beta = ${p.beta}, which a linear spring cannot represent`);
  if (p.delta_k !== 0) parts.push(`an extra stiffness of ${p.delta_k} on every spring. It has the same form as the known spring, so the data fix only the sum`);
  return parts.length ? `The generator adds ${parts.join(" and ")}.` : "The generator is exactly the known linear spring. Nothing is missing from the physics.";
}

const sci = (x: number) => (x !== 0 && Math.abs(x) < 1e-3 ? x.toExponential(2) : x.toFixed(4));

export function observations(study: OriginalStudy): Observation[] {
  const target = study.generator.projected_stiffness ?? study.generator.effective_linear_k;
  return study.models.map(m => ({
    model: m.model, role: MODEL_ROLES[m.model] ?? m.model, rmse50: m.mean_q_rmse_50, rmse200: m.mean_q_rmse_200,
    fittedK: m.mean_k_estimate, kGap: m.mean_k_estimate === null ? null : m.mean_k_estimate - target,
  }));
}

export function testLines(rows: Phase21Row[]): TestLine[] {
  return rows.map(r => {
    const dir = r.mean_difference > 0 ? `${r.second} is lower on average` : r.mean_difference < 0 ? `${r.first} is lower on average` : "no average difference";
    const what = r.metric === "position_rmse_step50_test" ? "position RMSE at step 50" : "absolute error of fitted k against 1.0";
    return {
      text: `${r.first} minus ${r.second}, ${what}: mean difference ${sci(r.mean_difference)}, ${dir}. ${r.first} is lower in ${r.first_lower_in_draws} of ${r.of_draws} draws.`,
      rejected: r["reject_at_0.05"], pHolm: r.p_holm, lowerCount: r.first_lower_in_draws, draws: r.of_draws,
    };
  });
}

export function buildProof(regimes: { id: string; physics: RegimePhysics }[], studies: Record<string, OriginalStudy>, rows: Phase21Row[], limitations: string[]): ProofStep[] {
  return regimes.map(r => {
    const study = studies[r.id];
    const obs = study ? observations(study) : [];
    const ranked = [...obs].sort((a, b) => a.rmse50 - b.rmse50);
    const best = ranked[0]?.model ?? "";
    const m0 = obs.find(o => o.model === "M0"), top = ranked[0];
    const lessons: string[] = [];
    if (top) {
      lessons.push(`Lowest step-50 position RMSE: ${top.model} (${top.role}) at ${sci(top.rmse50)}, mean over seeds on ${study.n_trajectories_per_row} held-out trajectories.`);
      if (m0 && top.model !== "M0") lessons.push(`The known-physics model M0 reaches ${sci(m0.rmse50)}, which is ${(m0.rmse50 / top.rmse50).toFixed(1)} times the best value.`);
      if (top.model === "M0") lessons.push(r.physics.delta_k !== 0
        ? "The missing stiffness has the same form as the known spring, so refitting k absorbs it. The known model is the best choice here and extra capacity does not help."
        : "With nothing missing from the physics, the known model is already the best choice and extra capacity does not help.");
    }
    const fitted = obs.filter(o => o.fittedK !== null);
    if (fitted.length) {
      const target = study.generator.projected_stiffness ?? study.generator.effective_linear_k;
      const label = study.generator.projected_stiffness !== null ? "projected stiffness" : "effective linear k";
      lessons.push(`Fitted k is a decomposition coefficient, not an identified constant. Against the ${label} ${target.toFixed(3)}: ${fitted.map(o => `${o.model} ${o.fittedK!.toFixed(3)}`).join(", ")}.`);
    }
    const tests = testLines(rows.filter(x => x.regime === r.id));
    const caveats = [
      "Held-out trajectories of one synthetic generator, three seeds per model. This is not a claim about real hardware.",
      ...(tests.length ? ["Paired tests use ten data draws, so the smallest possible exact p is 0.00195. Only the frozen-protocol tests are confirmatory."] : ["No frozen-protocol paired test covers this regime. Read the table as descriptive."]),
      ...limitations.slice(1, 2),
    ];
    return { regime: r.id, title: `${r.id}: ${r.physics.c > 0 ? "damped" : r.physics.beta > 0 ? "cubic stiffening" : r.physics.delta_k !== 0 ? "stiffness shift" : "ideal spring"}`, mismatch: mismatchText(r.physics), observations: obs, best, lessons, tests, caveats };
  });
}
