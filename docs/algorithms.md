# Algorithms

The spec our code implements: numbered equations and pseudocode for the baseline planner, the SAC
agent and the guided planner. Symbols are defined in `docs/notation.md`. Facts about how upstream
LeWM plans (latent size, action blocks and scaling, evaluation protocol) are in the README section
"How LeWM plans" and are not repeated here.

- Code cites equations as `(Eq. n)` and uses the upper-case pseudocode labels as phase comments.
- Equation numbers are stable: append new ones, never renumber.
- When the method changes, update this file in the same change. A local departure that doesn't
  change the method gets a `# DEVIATION:` comment in code instead.
- Items marked **open** are not decided yet. Resolve them here before coding them.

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
one action block, so a_t ∈ ℝ^A and γ discounts per block.

**Eq. 3** r_t = d(z_t, z_g) − d(z_{t+1}, z_g)  (latent progress toward the goal)

**Eq. 4** a_t = tanh(u_t), u_t = μ_φ(z_t, z_g) + σ_φ(z_t, z_g) ⊙ ε, ε ~ N(0, I)
  log π_φ(a_t | z_t, z_g) = log N(u_t; μ_φ, σ_φ²) − Σ_i log(1 − tanh²(u_{t,i}))

**Eq. 5** y = r_t + γ (min_i Q̄_i(z_{t+1}, a′, z_g) − α log π_φ(a′ | z_{t+1}, z_g)), a′ ~ π_φ(· | z_{t+1}, z_g)

**Eq. 6** L_Q = E[Σ_i (Q_i(z_t, a_t, z_g) − y)²]

**Eq. 7** L_π = E[α log π_φ(ã | z_t, z_g) − min_i Q_i(z_t, ã, z_g)], ã ~ π_φ(· | z_t, z_g) (Eq. 4)

**Eq. 8** L_α = E[−α (log π_φ(ã | z_t, z_g) + ℋ̄)]

**Eq. 9** θ̄_i ← τ θ_i + (1 − τ) θ̄_i

```text
# SAMPLE START    o_t from the offline dataset; z_t = encode(o_t)
# RELABEL GOAL    o_g = a later frame of the same trajectory; z_g = encode(o_g)
# IMAGINE         a_t ~ π_φ (Eq. 4); ẑ_{t+1} from the world model; r_t by Eq. 3; store in replay
# UPDATE CRITICS  minimize L_Q (Eqs. 5–6) on a replay minibatch
# UPDATE ACTOR    minimize L_π (Eq. 7)
# UPDATE TEMPERATURE  minimize L_α (Eq. 8)
# UPDATE TARGETS  Eq. 9
```

## 3. SAC-guided CEM

Two changes to Section 1, usable separately (the ablations) or together.

**Policy proposals.** N_π of the N candidates come from rolling π_φ through the world model from
z_t (Eq. 4 at each block); the other N − N_π are Gaussian as in Section 1.

**Critic scoring.** Candidates are ranked by the objective below instead of Eq. 1 (CEM keeps the K
with the highest J, i.e. minimizes −J):

**Eq. 10** J = Σ_{k=0}^{H−1} γ^k r_{t+k} + γ^H min(Q₁, Q₂)(ẑ_{t+H}, a_{t+H}, z_g), with r_{t+k} by
Eq. 3 on predicted latents

```text
μ ← 0 (or warm start), σ ← σ₀
repeat I times:
    # SAMPLE     N − N_π Gaussian candidates as in Section 1
    # PROPOSE    N_π candidates by rolling π_φ through the world model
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
| LeWM + SAC | none: act with π_φ directly | none |
| Proposals only | Gaussian + policy | Eq. 1 |
| Critic only | Gaussian | Eq. 10 |
| SAC-guided CEM | Gaussian + policy | Eq. 10 |

## 4. Evaluation

Success rate on held-out goals, reported as mean ± 95% CI over 5 seeds, with hypothesis tests
against the baseline. Also plot success against goal distance and against compute per decision
(N × I rollouts). The episode protocol is upstream's; see the README.

## Open questions

- **d in Eq. 3:** squared L2 (matching Eq. 1) or L2?
- **State for SAC:** the predictor conditions on h = 3 latents. Do π_φ and Q_i see only z_t, or
  the same history?
- **Action range:** tanh bounds actions to ±1 in z-scored space, about ±1 std of the dataset's
  actions. Rescale (a = c · tanh(u)), and with what c?
- **a_{t+H} in Eq. 10:** the policy mean at ẑ_{t+H}, or a sample?
- **Proposals per iteration:** are the N_π policy candidates redrawn every CEM iteration or only
  in the first?
- **Temperature:** tuned by Eq. 8 with ℋ̄ = −A, or fixed α?
- **Termination:** does an imagined episode end when the goal is reached (and if so, by what
  threshold), or only at a fixed length?
- **Goal offset:** how far ahead in the trajectory is z_g sampled during training?
