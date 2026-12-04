# Algorithms

The spec our code implements: numbered equations and pseudocode for the baseline planner, the SAC
agent and the guided planner. Symbols are defined in `docs/notation.md`. Facts about how upstream
LeWM plans (latent size, action blocks and scaling, evaluation protocol) are in the README section
"How LeWM plans" and are not repeated here.

- Code cites equations as `(Eq. n)` and uses the upper-case pseudocode labels as phase comments.
- Equation numbers are stable: append new ones, never renumber.
- When the method changes, update this file in the same change. A local departure that doesn't
  change the method gets a `# DEVIATION:` comment in code instead.
- A new question about the method goes under "Open questions" at the end, with its evidence,
  for the user to decide. Once decided, it moves into the text above and into "Decisions".

## 1. Baseline: LeWM + CEM (upstream, unmodified)

The frozen world model encodes o_t to z_t and predicts ẑ_{t+1} from the last h latents and action
blocks. A candidate plan a_{t:t+H−1} is rolled out to ẑ_{t+H} and scored by the squared distance to
the goal latent (`JEPA.criterion` in `lewm/jepa.py`):

**Eq. 1** C = ‖ẑ_{t+H} − z_g‖²₂ (summed over the D latent dimensions; minimized)

CEM (`CEMSolver.solve` in stable-worldmodel 0.1.1), per replan:

```text
μ ← 0 (or warm start), σ ← σ₀                                   shapes (H, A)
repeat I times:
    # SAMPLE     a⁽ⁿ⁾ = μ + σ ⊙ ε⁽ⁿ⁾, ε⁽ⁿ⁾ ~ N(0, I), n = 1..N;  a⁽¹⁾ = μ
    # EVALUATE   C⁽ⁿ⁾ by Eq. 1, rolling each a⁽ⁿ⁾ through the world model
    # SELECT     the K candidates with lowest C
    # REFIT      Eq. 2
return μ
```

**Eq. 2** μ ← mean of the K elites, σ ← std of the K elites (per block and action dimension)

The environment executes the returned plan's first blocks (all H on Push-T), then replans (MPC).

## 2. SAC inside the frozen world model

Goal-conditioned SAC (Haarnoja et al., 2018) trained only on imagined transitions. One SAC step is
one action block, so a_t ∈ ℝ^A and γ discounts per block. The policy and critics see the latent
history, the predictor's context of h = 3 latents (one frame shows no velocity); in the equations
below, z_t stands for that history z_{t−h+1:t}.

**Eq. 3** r_t = d(z_t, z_g) − d(z_{t+1}, z_g), d(z, z′) = ‖z − z′‖²₂  (latent progress toward the
goal, on the newest latent). d is Eq. 1's distance, so a plan's rewards telescope:
Σ_{k=0}^{H−1} r_{t+k} = d(z_t, z_g) − d(ẑ_{t+H}, z_g).

**Eq. 4** a_t = c · tanh(u_t), u_t = μ_φ(z_t, z_g) + σ_φ(z_t, z_g) ⊙ ε, ε ~ N(0, I)
  log π_φ(a_t | z_t, z_g) = log N(u_t; μ_φ, σ_φ²) − Σ_i log(1 − tanh²(u_{t,i})) − A log c
  c is the largest |z-scored action| in the dataset, so tanh's range covers the data (c = 1 is
  plain SAC).

**Eq. 5** y = r_t + γ (min_i Q̄_i(z_{t+1}, a′, z_g) − α log π_φ(a′ | z_{t+1}, z_g)), a′ ~ π_φ(· | z_{t+1}, z_g)

**Eq. 6** L_Q = E[Σ_i (Q_i(z_t, a_t, z_g) − y)²]

**Eq. 7** L_π = E[α log π_φ(ã | z_t, z_g) − min_i Q_i(z_t, ã, z_g)], ã ~ π_φ(· | z_t, z_g) (Eq. 4)

**Eq. 8** L_α = E[−α (log π_φ(ã | z_t, z_g) + ℋ̄)], ℋ̄ = −A; α is tuned by this loss throughout

**Eq. 9** θ̄_i ← τ θ_i + (1 − τ) θ̄_i

```text
# SAMPLE START    o_{t−h+1:t} from the offline dataset; z_{t−h+1:t} = encode(o_{t−h+1:t})
# RELABEL GOAL    o_g = the frame Δ ~ U[5, 75] env steps later in the same trajectory; z_g = encode(o_g)
# IMAGINE         T_I = 10 blocks: a_t ~ π_φ (Eq. 4); ẑ_{t+1} from the world model; r_t by Eq. 3;
#                 store in replay. Fixed length, no termination (near the goal r_t ≈ 0).
# UPDATE CRITICS  minimize L_Q (Eqs. 5–6) on a replay minibatch
# UPDATE ACTOR    minimize L_π (Eq. 7)
# UPDATE TEMPERATURE  minimize L_α (Eq. 8)
# UPDATE TARGETS  Eq. 9
```

## 3. SAC-guided CEM

Two changes to Section 1, usable separately (the ablations) or together.

**World-model context.** Every CEM method predicts as upstream's planner does: the predictor
starts from the newest latent z_t alone (its context grows to h during the rollout), so all
methods see the same predicted latents for the same plan. The agent itself always sees the
latent history z_{t−h+1:t}; during evaluation each environment's last frames and executed action
blocks are tracked, and before the episode's start the first frame is repeated with zero
(z-scored mean) action blocks, the same padding as training windows near an episode's start.

**Policy proposals.** N_π of the N candidates come from rolling π_φ through the world model from
z_t (Eq. 4 at each block); the other N − N_π are Gaussian as in Section 1. They are drawn once per
planning call and kept in every iteration (TD-MPC2 does the same). N_π = 15 of N = 300 by default
(TD-MPC2's ≈5%), swept as part of the compute study.

**Critic scoring.** Candidates are ranked by the objective below instead of Eq. 1 (CEM keeps the K
with the highest J, i.e. minimizes −J):

**Eq. 10** J = Σ_{k=0}^{H−1} γ^k r_{t+k} + γ^H min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g), with r_{t+k} by
Eq. 3 on predicted latents and a_{t+H} ~ π_φ(· | ẑ_{t+H}, z_g) a policy sample (as TD-MPC2)

```text
μ ← 0 (or warm start), σ ← σ₀
# PROPOSE    N_π candidates by rolling π_φ through the world model, once per call
repeat I times:
    # SAMPLE     N − N_π Gaussian candidates as in Section 1
    # EVALUATE   J by Eq. 10 (critic scoring) or C by Eq. 1 (proposals-only ablation)
    # SELECT     the K best candidates
    # REFIT      Eq. 2
return μ
```

Both changes go in stable-worldmodel's `CEMSolver.solve` (sampling) and the model's `get_cost`
(scoring), wrapped in our own modules; `lewm/` stays unmodified.

| Method | Candidates | Score |
|---|---|---|
| LeWM + CEM (baseline) | Gaussian | Eq. 1 |
| LeWM + SAC | none: act with π_φ's mean c · tanh(μ_φ) at every block (closed loop) | none |
| Proposals only | Gaussian + policy | Eq. 1 |
| Critic only | Gaussian | Eq. 10 |
| SAC-guided CEM | Gaussian + policy | Eq. 10 |

## 4. Evaluation

The dataset's episodes are split once, by episode with a fixed seed: 90% train, 5% validation,
5% test. The agent trains only on train, validation during training uses validation, and every
reported result uses test, so goals are truly held out. The baseline is also run once on
upstream's protocol (every episode, seed 42) to check it against the paper.

Success rate on held-out goals, reported as mean ± 95% CI over 5 seeds, each method compared with
the baseline by a paired t-test by seed (each seed evaluates every method on the same 50
episodes). Goals are 25 env steps ahead (upstream's protocol, for comparison with the paper),
and 50 and 75 steps ahead with a budget of twice the offset: LeWM + CEM already succeeds 96% of
the time at 25, so longer goals are where value beyond the horizon can show. Also plot success
against goal distance and against compute per decision (N × I rollouts). The episode protocol
is otherwise upstream's; see the README.

The compute study varies N ∈ {75, 150, 300} with K = 30 and I = 30 for every CEM method, and
N_π ∈ {15, 30, 75} for the methods with proposals, at the 25-step goals.

## Decisions

Decided 2026-12-03 from the sources: LeWM = Maes et al. (2026), arXiv 2603.19312 v3; TD-MPC2 =
Hansen et al. (2024), paper and official code.

| Question | Decision | Why |
|---|---|---|
| d in Eq. 3 | Squared L2 | LeWM's planning cost is squared L2 on the last latent (LeWM §3.2, Eq. 4); rewards then telescope to the baseline cost |
| State for SAC | Latent history, h = 3 | LeWM's predictor uses h = 3 on Push-T (LeWM App. D); one frame shows no velocity |
| Action scale c | Largest \|z-scored action\| in the dataset: 9.836 | Not in the paper; z-scoring is in `lewm/eval.py`. Measured in roadmap step 1 (99th percentile 3.0) |
| a_{t+H} in Eq. 10 | A policy sample | TD-MPC2's value estimate does the same (code, `_estimate_value`) |
| Proposals per call | Drawn once, kept every iteration | TD-MPC2 (code, `_plan`) |
| N_π | 15 of 300, swept | TD-MPC2 uses 24 of 512 (config `num_pi_trajs`) |
| Temperature | Tuned by Eq. 8, ℋ̄ = −A | Reward scale under squared L2 isn't known in advance; TD-MPC2 saw no difference (§3.1) |
| Termination | None; T_I = 10 blocks | Neither paper defines latent goal-reaching; progress reward ≈ 0 at the goal |
| Training goal offset | Δ ~ U[5, 75] env steps | Covers the evaluation offsets; LeWM evaluates at 25 (LeWM App. F.1) |
| Evaluation distance | 25, 50 and 75 steps | LeWM + CEM is at 96.0 ± 2.83% at 25 (LeWM Table 5) |
| Held-out episodes | Split by episode, fixed seed: 90% train, 5% validation, 5% test | Upstream evaluates on episodes LeWM trained on; our claim is about goals the agent never trained on. Upstream's protocol is kept once, to check the baseline against LeWM's 96% |
| Significance test | Paired t-test by seed | LeWM runs none; our seeds share episodes across methods |
| World-model context in guided planning | The newest latent only, as upstream's planner; the agent sees the tracked h-latent history | User, 2026-12-03: every CEM method then predicts exactly as the baseline does, so the ablations differ only in proposals and scoring |
| LeWM + SAC alone | Closed loop: c · tanh(μ_φ) at every block | User, 2026-12-03: "act with π_φ directly" |
| Compute sweep | N ∈ {75, 150, 300} (K = 30, I = 30); N_π ∈ {15, 30, 75} | Our choice, 2026-12-03: N_π as the roadmap; N halves twice from upstream's 300 while K stays below N |

## Open questions

**Action scale c: the maximum lets SAC exploit the world model (found 2026-12-04).** With
c = max |z-scored action| = 9.836 (an outlier: the 99.9th percentile is 4.3, the 99th 3.0), the
policy of the main run (`configs/train_sac/pusht.yaml`, job 307352) saturates at ±c by iteration
200: median |a| = 9.8 with 79% of action dimensions above 9, against an expert median of 0.56.
LeWM rates those out-of-data blocks better than the expert's (predicted Eq. 3 reward 69.6 vs
37.6 on validation states, 25-step goals) because its predicted latents shrink toward the origin
(|ẑ| 9.1 vs 13.9 for real frames), which lowers d(ẑ, z_g) for any goal. Imagined reward rises
while the agent, acting alone in the real environment, leaves the arena (validation success
0–5%, position error ~1600). Options:

1. Keep c = max (as decided above) and report the exploitation.
2. c = the 99th percentile of |z-scored action| (3.011): still covers almost all of the data,
   without the outlier. Run as `configs/train_sac/pusht_action_scale_q99.yaml` (job 307468),
   evaluated with the `pusht_<method>_q99*.yaml` configs, so both are ready to compare.
3. Keep c and penalize out-of-data actions or latents (a method change not yet specified).

More evidence (256 training starts, the policy rolled 100 blocks through LeWM; diagnostic, not
a reported result). At iteration 300 the c = max agent collapses the predicted latent in one
block (|ẑ| 5.9; reward +92 on the first block, then ≈ 0, goal distance frozen at ≈ 221 from
≈ 296). The c = q99 agent at iteration 200 keeps realistic latents (|ẑ| ≈ 12), closes the
distance over its 10 trained blocks (296 → 260) and drifts back beyond them (312 at 100). In
both, min(Q₁, Q₂) at the start underestimates the 100-block discounted return by ≈ 100
(clipped double-Q bias compounding over γ = 0.99's horizon of ~100 blocks) but ranks starts
like it (correlation 0.97 and 0.77), and only the ranking enters CEM's selection by J.

Evaluation of both final agents (test split, 5 seeds × 50 episodes, N = 300, N_π = 15;
`notebooks/results.ipynb`). Success rate at 25 / 50 / 75-step goals:

| Method | c = max (9.836) | c = q99 (3.011) |
|---|---|---|
| LeWM + CEM (no agent) | 0.876 / 0.444 / 0.188 | same |
| LeWM + SAC | 0.020 / 0.004 / 0.000 | 0.108 / 0.028 / 0.012 |
| Proposals only | 0.504 / 0.160 / 0.088 | 0.812 / 0.400 / 0.232 |
| Critic only | 0.152 / 0.048 / 0.008 | 0.240 / 0.116 / 0.060 |
| SAC-guided CEM | 0.088 / 0.036 / 0.012 | 0.224 / 0.136 / 0.072 |

The q99 agent beats c = max in every method at every goal distance. No agent-based method beats
the baseline (paired t-test over seeds, p ≤ 0.02 for every one below it), except q99 proposals
only at 75-step goals, which is above it but not significantly (0.232 vs 0.188, p = 0.13).
Scoring by J (critic only, guided) costs far more than proposing does (proposals only), with
both agents. This raises a second question: whether J's terminal term γ^H min(Q₁, Q₂) should
be weighted or normalized against the reward sum. In training, mean |Q| is ≈ 50 (c = max) to
≈ 200 (q99), biased by ≈ 100, while the imagined reward is ≈ 9 per block. That would be a method
change, and it is not yet specified.
