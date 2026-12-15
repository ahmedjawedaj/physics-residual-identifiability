# Prior-art matrix (verified reference metadata through 2026-11-09)

**Readiness:** Closest four papers checked at publication/abstract level and compared conceptually. Eleven additional influential references are recorded for background. This is **not** a full systematic, paper-by-paper reproduction or proof of novelty. The implemented projection penalty is not identified as the exact algorithm of prior literature.

| Paper | Year | Prior contribution | Closest overlap / distinction from our project | Priority |
|---|---:|---|---|---|
| Yin et al., APHYNITY [1] | 2021 | Physics/learned decomposition and regularization with qualified uniqueness assumptions | Addresses our central partition; must compare assumptions, not claim additive residual is novel | **Direct** |
| Giampiccolo et al., Hybrid Neural ODE identifiability [2] | 2024 | Mechanistic parameter tuning and a posteriori identifiability in partially known biological dynamics | Closest novelty conflict to our parameter compensation and profiles | **Direct** |
| Györök et al., Orthogonal projection regularization [3] | 2025 | Orthogonal projection penalty for additive model augmentation | Our M4 is a simplified per-window adaptation, not a reproduction | **Direct** |
| Györök et al., Orthogonal-by-construction augmentation [4] | 2026 | System ID parameterization eliminating representational overlap under model assumptions | Strongest directly relevant competing method; no faithful implementation yet | **Direct** |
| Wang et al., Alternating Neural Integrators [5] | 2026 | Missing-physics correction of executable prior simulators, error analysis | Addresses hybrid correction and differentiability; different solver-interleaving problem | Methodological |
| Rackauckas et al., Universal Differential Equations [6] | 2020 | Unified framework for combining known differential equations and learned terms | General setting and tools already established | Foundational |
| Sánchez-González et al., Graph Network Simulators [7] | 2020 | Learned graph-based physical simulation and rollout generalization | Graph interaction learning is not a novelty claim here | Foundational |
| Kochkov et al., NeuralGCM [8] | 2024 | Hybrid dynamics plus learned atmospheric parameterizations | Domain-specific demonstration of physics-learning with coupled dynamics | Contextual |
| Greydanus et al., Hamiltonian Neural Networks [9] | 2019 | Structural inductive biases and energy conservation in learned dynamics | Conservation diagnosis relevant to R0/R2 | Contextual |
| Cranmer et al., Lagrangian Neural Networks [10] | 2020 | Lagrangian modeling and conservation without canonical coordinates | Alternate mechanics inductive bias, not same decomposition | Contextual |
| Brunton et al., SINDy [11] | 2016 | Sparse identification of governing equations | Our B5 fitted term basis is closely related to fixed-library equation identification | Methodological |
| Chen et al., Neural ODE [12] | 2018 | Differentiable continuous-time neural dynamics | Training baseline context; not identifiability guarantee | Foundational |
| Raissi et al., PINNs [13] | 2019 | Governing-law constraints in neural modeling | Nearby physics-constrained learning, different loss and assumptions | Contextual |
| Köhler et al., APEBench [14] | 2024 | PDE neural rollout benchmarks and evaluation methods | Supports long-horizon evaluation standards; different PDE scope | Contextual |
| Gruver et al., Deconstructing HNN Inductive Biases [15] | 2022 | Shows performance may reflect simpler modeling choices, not asserted structure | Warns against attributing gains to a constraint without matched controls | Methodological |

## Research novelty position

**Established, not claimed as new:** additive learned residuals, Hamiltonian/physical biases, projection orthogonalization, classical identifiability ambiguities, missing-physics correction, graph simulator dynamics.

**Empirically demonstrated here so far:** an exact gauge transformation in the implemented graph residual architecture; changing population-dependent projection targets under finite damping and cubic excitation; a controlled R1/R2 contrast with O1/B5 and trajectory-only M2/M4; improvements and failures depending on regularization strength and validation protocol.

**Candidate for future originality (NOT CLAIMED):** excitation-conditioned **gauge-invariant total-force projection stability** as a diagnostic of unstable physical interpretation. Requires comparison with standard validation loss, profile-likelihood approaches and published orthogonalization methods on held-out new physics families. The diagnostic cannot, by itself, uniquely recover k.

## References and verified URLs

1. https://openreview.net/pdf?id=kmG8vRXTFv
2. https://doi.org/10.1038/s41540-024-00460-3
3. https://proceedings.mlr.press/v283/gyorok25a.html
4. https://doi.org/10.1016/j.ifacsc.2026.100376
5. https://doi.org/10.1038/s41467-026-74002-2
6. https://arxiv.org/abs/2001.04385
7. https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html
8. https://www.nature.com/articles/s41586-024-07744-y
9. https://greydanus.github.io/2019/05/15/hamiltonian-nns/
10. https://arxiv.org/abs/2003.04630
11. https://doi.org/10.1073/pnas.1517384113
12. https://proceedings.neurips.cc/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html
13. https://doi.org/10.1016/j.jcp.2018.10.045
14. https://proceedings.neurips.cc/paper_files/paper/2024/hash/d9875ebcf74bccdc5076acab0dbee62c-Abstract-Datasets_and_Benchmarks_Track.html
15. https://arxiv.org/abs/2202.04836
