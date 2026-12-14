# Handoff: status, findings and next steps

Last updated 2026-12-14. For a developer taking the project over. `docs/algorithms.md` specifies
the method; this file says what happened when we ran it, why the first agents lost to the
baseline, what fixed part of it, and what to try next. Symbols are as in `docs/notation.md`.

## December 14 follow-up on Push-T

- **Budget (E17–E21).** At 75-step goals on ten fresh evaluation seeds, 50 plans × 5
  rounds with critic scoring reached 34.6% in 0.114 s per decision. The full baseline
  reached 17.4% in 1.999 s. At 1,500 rollouts, 100 × 15 and 150 × 10 reached 47.6%
  and 46.2% with the γ = 0.95 checkpoint. The difference between them is inconclusive.
- **Terminal value (E19).** Keeping intermediate distance rewards but removing Q from
  the score changed 75-step success from 46.2% to 12.6% and 25-step success from 59.6%
  to 74.4%. The value helps on distant goals and hurts up close.
- **Switching (E22–E23).** Recheck squared latent distance every 25 steps. Rank by
  terminal distance up to 303.24 (validation cutoff) and by the critic objective above
  it. Across equally weighted offsets, switching beat always critic with both checkpoints
  (66.2% vs 52.7% and 61.5% vs 56.8%). At 25 steps plain CEM still won. The gain over
  always critic at 75 steps was inconclusive on the second checkpoint.
- See [the experiment log](experiments.md#e22-reconsider-the-scoring-rule-every-25-steps)
  for the simulator comparisons and replay command. These are opt-in diagnostics.
  The shared planner and defaults are unchanged. Next, repeat the fixed cutoff with
  E15's other training seeds before generalizing beyond the two seed-0 checkpoints.

## Where things stand

- Every stub is implemented and checked, on `main` since 2026-12-12 (branch `integrate-main`).
  The checks and every experiment's settings, runs and results are in `docs/experiments.md`.
- The baseline matches upstream episode for episode (96% on upstream's protocol,
  `configs/eval_planner/pusht_baseline_upstream.yaml`). On our held-out test split it reaches
  0.876 at 25-step goals.
- Four SAC agents are trained, 3000 iterations each (E4, E10 in `docs/experiments.md`):
  - progress reward (Eq. 3), γ = 0.99, with action scale c = max (9.836) or c = q99 (3.011);
    ≈ 4.5 h each on a T4;
  - distance reward (Eq. 11, s = 270), c = q99, γ = 0.9 or 0.95; ≈ 2–2.5 h each on a V100.
- Every evaluation in the spec has run: 5 seeds × 50 test episodes per method and goal distance,
  plus the compute sweep. Evaluation loads `checkpoint_best.pt` (decided 2026-12-12), and every
  agent result was re-run with it. For c = max that checkpoint is from iteration 1, essentially
  untrained; the trained (final) checkpoint's results are kept in `docs/experiments.md`.
- `integrate-main` merged Oliver's independent implementation of steps 1–4 (GitHub `main`,
  2026-12-12) into this code: the structure and validated code are kept, and his generic-h
  imagination, replay-buffer checks, h = 1 guards, action-scale measurement, evaluation checks and
  loading an agent's settings from its checkpoint are ported. The SAC agent's h stays 3; the code
  also runs h = 1.
- Headline: with the progress-reward agents, no agent-based method beats LeWM + CEM. Three causes
  are diagnosed below; none of them is the world model being wrong on the data it was trained on.
  Retraining SAC with the distance reward fixed the main one (finding 2). With those agents every
  method beats LeWM + CEM at 75-step goals (critic only 0.480 vs 0.188), ties it at 50, and still
  loses at 25. Two more training seeds per agent (E15) replicate the 75-step gain for every
  CEM-based method; over three seeds critic only with γ = 0.95 scores 0.444. Replanning every
  block or a longer CEM horizon doesn't give the baseline the same gain (E14).
- Action clipping (E9) and low-compute CEM (E11) were also tried. Neither helped.

## Results

Success on the test split, 5 seeds × 50 episodes, N = 300, N_π = 15, `checkpoint_best.pt`, at
25 / 50 / 75-step goals. `docs/experiments.md` has the full tables (E3, E5, E6, E9–E11) with
confidence intervals, p-values and the final-checkpoint results. LeWM + CEM (no agent) scores
0.876 / 0.444 / 0.188.

| Method | Progress, c = max (best = iteration 1) | Progress, c = q99 (iteration 2550) | Distance, γ = 0.9 (iteration 1900) | Distance, γ = 0.95 (iteration 2200) |
|---|---|---|---|---|
| LeWM + SAC | 0.020 / 0.008 / 0.004 | 0.108 / 0.044 / 0.020 | 0.408 / 0.300 / **0.312** | 0.360 / 0.264 / **0.304** |
| Proposals only | 0.684 / 0.224 / 0.104 | 0.792 / 0.436 / 0.180 | 0.652 / 0.416 / **0.380** | 0.724 / 0.420 / **0.312** |
| Critic only | 0.768 / 0.356 / 0.172 | 0.228 / 0.144 / 0.060 | 0.724 / 0.436 / **0.436** | 0.680 / 0.468 / **0.480** |
| SAC-guided CEM | 0.600 / 0.192 / 0.084 | 0.216 / 0.124 / 0.036 | 0.648 / 0.364 / **0.384** | 0.620 / 0.356 / **0.360** |

- **Bold** is above the baseline (p ≤ 0.05, paired by seed). Every method with either
  distance-reward agent beats LeWM + CEM at 75-step goals. Nothing beats it at 50-step goals
  (critic only, γ = 0.95, comes closest: 0.468 vs 0.444, p = 0.18), and nothing at 25-step goals.
- With the progress reward, q99 proposals only came closest (0.436 and 0.180 at 50 and 75-step
  goals, not significantly different from the baseline).
- The table's distance-reward columns are each one training run (seed 0). Its validation
  success is noisy (20 episodes every 50 iterations), and the best checkpoint is picked on it.
  E15 trained each agent with seeds 1 and 2: at 75-step goals every CEM-based method still beats
  LeWM + CEM with every new seed, but seed 0 was the luckiest in every row. Three-seed means:
  critic only 0.387 (γ = 0.9) / 0.444 (γ = 0.95), guided CEM 0.339 / 0.340, proposals only
  0.340 / 0.291, SAC alone 0.299 / 0.237 (SAC alone with γ = 0.95 is no better than the baseline
  with the new seeds).
- More replanning or a longer horizon (E14): LeWM + CEM replanning after every block scores
  0.316 / 0.208 at 50 / 75-step goals; with H = 10 or 15 blocks it falls to 0.196 / 0.076 and
  0.104 / 0.068. So the long-goal gain comes from the critic, not from the baseline's horizon.
- The c = max column is a nearly untrained agent. Its trained (final) checkpoint scores 0.152
  with critic only and 0.088 guided at 25 steps. That the untrained critic does better is itself
  evidence for finding 2 below.
- Compute sweeps (E6, E11; 25-step goals): more policy proposals don't help, and no agent-based
  setting reaches the baseline at the same N or I, with any agent. Planning takes ≈ 2.0 s per
  decision at N = 300, I = 30, ≈ 0.6 s at N = 75 and ≈ 0.35 s at I = 5; SAC alone takes 0.01 s.
- Budget sweep (E12, E13; γ = 0.9 agent, N ∈ {30, 50, 100, 150, 300}, K = N/10, every goal
  distance): critic only beats LeWM + CEM at every N at 75-step goals, and from N = 30 up beats
  LeWM + CEM at N = 300 there (p ≤ 0.02); it helps at 50-step goals only for N ≤ 50. Actor
  proposals help only at 75-step goals, lower success when added to critic scoring, and get
  worse as N_π grows (N_π = 15 of 300 is best everywhere).
- Action clipping (E9, |a| ≤ 3.011): no effect on the baseline (0.872 / 0.424 / 0.184) or on the
  q99 agent's methods.

## Why the progress-reward agents lose

Two diagnostics, neither a reported result. The first (2026-12-04) rolled each training policy
through LeWM. The second (2026-12-12, `scripts/diagnose_planners.py`) took 50 test starts
per goal distance and 232 plans per start: the expert's actions, CEM's first-iteration Gaussian,
both policies' proposals, SAC alone (closed loop on real frames), and the plans and final
candidates of real CEM runs (baseline, critic only, proposals only). Every plan was predicted by
LeWM, scored by C and by J with both agents, executed open loop in the simulator with the frame
after each block encoded, and judged by the environment's success test. Its success figures are
for one 25-step plan without replanning, so they are lower than the evaluation's.

### 1. SAC exploits LeWM when its actions leave the data (c = max)

- c = max is an outlier: the 99.9th percentile of |z-scored action| is 4.3 and the 99th 3.0.
- By iteration 200 the c = max policy saturates at ±c: median |a| = 9.8, with 79% of action
  dimensions above 9, against an expert median of 0.56.
- LeWM rates those blocks better than the expert's (predicted Eq. 3 reward 69.6 vs 37.6) because
  its predicted latents shrink toward the origin (|ẑ| 9.1 vs 13.9 for real frames), which lowers
  d(ẑ, z_g) for any goal. Imagined reward rises while the real agent leaves the arena.
- In the 2026-12-12 diagnostic, LeWM's squared error at the plan's end on this policy's actions is
  ≈ 220, against ≈ 6 on the expert's. |ẑ| is 5.6 against 14.4 real, and LeWM predicts the plan
  ends ≈ 150 closer to the goal than it does.
- c = q99 avoids most of this: error 31 at 25-step goals, and predicted − real cost −39.

### 2. Critic scoring cancels the plan's own progress

- Eq. 3's progress reward telescopes, so the critic learns V(s) ≈ d(s, z_g) + const. At a plan's
  end, min(Q₁, Q₂) against d(ẑ_{t+H}, z_g) has slope 0.84–0.89 (q99) and 0.96–0.99 (max), with
  R² ≥ 0.90 at every goal distance.
- In Eq. 10 the terminal term then gives back most of the reward sum. J's weight on where a plan
  ends is 1 − γ^H · slope: 0.16–0.20 (q99) and 0.06–0.09 (max) of the baseline's. The critic's
  noise decides the ranking.
- Within-start Spearman correlation with the real latent cost, at 25 / 50 / 75-step goals:

  | Score | 25 | 50 | 75 |
  |---|---|---|---|
  | −C (baseline) | 0.81 | 0.72 | 0.60 |
  | J, q99 agent | 0.29 | 0.31 | 0.20 |
  | γ^H min(Q₁, Q₂) alone | −0.78 | −0.64 | −0.56 |

- Choosing among the same 225 plans per start, −C picks one that succeeds within 25 steps for
  64% of 25-step starts, and J (q99) for 4%.
- Weighting the terminal term by 0.1 or 0.3 is no better than dropping it, and dropping it is the
  baseline. So the earlier question of weighting or normalizing γ^H min(Q₁, Q₂) is answered: no.
- The best-checkpoint rerun confirms it. The c = max critic at iteration 1 has not yet learned
  value ≈ distance (slope 0.02–0.06), so J ranks plans like −C (Spearman 0.82 vs 0.83 at 25-step
  goals), and critic-only planning with it nearly matches the baseline (0.768 vs 0.876). The
  trained q99 critic at iteration 2550 still has slope 0.80–0.90 and loses badly.
- The critic's bias is a smaller issue. At the start, min(Q₁, Q₂) underestimates the 100-block
  discounted return by ≈ 100 (clipped double-Q bias over γ = 0.99's horizon) but ranks starts
  like it (correlation 0.97 for c = max, 0.77 for q99).
- The same cancellation likely starves SAC's actor. Q varies with the next latent's distance by
  only 1 − γ · slope. The q99 policy's own plans end about halfway to the goal even in imagination:
  predicted cost ≈ 150, from ≈ 274 at the start, for 25-step goals. Acting alone in one 25-step
  plan it succeeds 2% of the time.
- **Fixed by the distance reward (E10).** With r_t = −d(z_{t+1}, z_g)/s (Eq. 11), Q falls as a
  plan ends farther from the goal: slope −0.008 to −0.014 against +0.84 to +0.87 for q99. Critic
  only at 25-step goals goes from 0.228 to 0.724, and SAC alone from 0.108 to 0.408. J still ranks
  single plans by their real latent cost worse than −C (Spearman 0.60 vs 0.81 at 25-step goals),
  because it also rewards being near the goal partway through a plan. That is why critic scoring
  still loses at 25-step goals.

### 3. CEM itself exploits LeWM at long goals

- LeWM is accurate on in-data actions. The squared error of ẑ_{t+5} is 5–6 for the expert's blocks
  and 7–9 for CEM's Gaussian samples, against d(z_t, z_g) ≈ 270–390.
- When the goal is out of reach, the baseline optimizer drifts out of the data:

  | Goal distance (env steps) | 25 | 50 | 75 |
  |---|---|---|---|
  | Largest z-scored action in CEM's plan (data q99 = 3.0) | 2.3 | 3.5 | 6.2 |
  | Squared error of ẑ_{t+5} | 15 | 66 | 93 |
  | \|ẑ_{t+5}\| predicted vs real frame | 13.9 vs 13.8 | 12.5 vs 13.3 | 8.9 vs 13.5 |
  | Predicted − real cost | −10 | −75 | −122 |

- This is the same latent shrinkage as in finding 1. It is part of why long goals are hard for
  every method, not only for the agents.
- Clipping CEM's actions to the data's range (E9) doesn't change the baseline at any goal
  distance, so large actions are a symptom rather than the limit.
- The distance-reward critic is less fooled by it. At 75-step goals −C prefers the plans LeWM is
  most over-optimistic about (Spearman with predicted − real cost −0.73), the new Q much less so
  (−0.26), and critic-scored CEM's plans are predicted less optimistically (−29 to −61 vs −103).
  That fits critic scoring winning at 75-step goals. It doesn't prove the cause, because the
  diagnostic scores one open-loop plan, not the closed loop.

### What is not the problem

- LeWM on in-data actions (above). Fine-tuning or unfreezing it is not needed unless plans must
  use actions outside the data, and keeping actions in range is cheaper.
- The latent cost as a guide to the task. Within a start, the real latent cost's Spearman
  correlation with the goal error (`State.goal_errors`: position / 20 + angle / (π/9)) is 0.79 /
  0.60 / 0.43 at 25 /
  50 / 75-step goals. Plans whose real cost is below 10 succeed 70% of the time at 25-step goals.
- The evaluation pipeline. Re-rendered frames encode like the dataset's (squared gap ≈ 0.4), and
  the expert's own 25-step plan succeeds every time.

## Decisions

The questions this section used to list (action scale c, the reward, action clipping) were decided
on 2026-12-12 and are recorded in `docs/algorithms.md`: c = q99 for new agents, the distance reward
(Eq. 11) compared at γ = 0.9 and 0.95, and clipping as a variant. No question is open there.

## Recommended next experiments

1. **Check that the long-goal win is value beyond the horizon, not replanning: done (E14).**
   Neither replanning every block nor H = 10 or 15 closes the gap; a longer horizon makes LeWM + CEM
   worse. Untested: whether more samples or iterations would rescue the longer horizon.
2. **Train each distance-reward agent with 2 more seeds: done for 75-step goals (E15).** The gain
   holds for every CEM-based method in every training seed. The new agents are not yet evaluated
   at 25 or 50-step goals.
3. **Low compute at long goals: done for N = 50 (E12).** With the γ = 0.9 agent, critic only at
   N = 50 beats LeWM + CEM at N = 300 at 75-step goals (0.352 vs 0.188, p = 0.007) and ties it at
   50. E16 tested 5 and 10 iterations at 75-step goals with γ = 0.95 and N = 300. Critic
   scoring won at 10 (40.0% vs 18.8%, paired p = 0.0033). At 5 the gain was uncertain
   (25.2% vs 13.6%, p = 0.061). Repeat 10 iterations with E15’s other training seeds.
4. **A score that ignores intermediate distances.** With Eq. 11, J sums the distance after every
   block. A score of −C/s + γ^H min(Q₁, Q₂) keeps −C's ranking within the horizon and adds the
   critic's value beyond it. The diagnostic can test it offline from `plans.npz` before any
   evaluation. It changes the method, so it needs the owner's decision.
5. **Widen the actor's proposals.** The trained π_φ is nearly deterministic where it acts. On 300
   dataset states (γ = 0.9 agent, `checkpoint_best.pt`) its pre-tanh std σ_φ has median 0.21
   (10–90%: 0.09–0.51), but half its pre-tanh means have |μ_φ| > 2, where tanh saturates. So 15
   proposals from one state differ by a median 0.05 per action dimension (z-scored; 90th
   percentile 0.39), against CEM's σ₀ = 1: N_π proposals are nearly N_π copies of one plan, which
   fits N_π = 25 never beating 15 (E12). Two ways to widen them, both applied before the world
   model steps so the agent reacts to its own perturbed rollout:
   - Scale the policy's own std: u = μ_φ + κ σ_φ ε, a = c · tanh(u), so actions stay within ±c.
     κ = 2, 4, 8 spread 15 proposals by a median 0.16, 0.61, 1.6 (at κ = 8 many actions sit at
     ±c). Needs a `std_scale` argument on the agent contract's `sample_actions`, with κ = 1 at the
     training calls and for a_{t+H} in Eq. 10.
   - Add noise to each proposed action block: a_{t+k} + σ_p ε′, ε′ ~ N(0, I). σ_p = 0.25, 0.5, 1.0
     spread them by a median 0.27, 0.52, 1.0. Needs only `guidance.propose_policy_candidates`.

   Suggested run: N ∈ {50, 300}, N_π = 30% of N, proposals only and guided CEM, 25/50/75-step
   goals, against E12/E13 at the same N. Both knobs were implemented and smoke-tested on
   2026-12-13, then removed so the presentation runs use the unchanged code; this changes the
   method, so it needs the owner's decision. A related option: centre CEM's first Gaussian on the
   actor's plan instead of mixing fixed proposals into the population.
6. **Optional: a second environment.** Two-Room (`swm/TwoRoom-v1`) has a wall with a doorway, so
   the straight-line latent cost misleads a 25-step planner exactly where value beyond the horizon
   should help. It needs a new `environments/tworoom/` package and one SAC run. Reacher has little
   headroom, and OGBench Cube is the most work and the most exposed to finding 3.

## Where things are

| What | Where |
|---|---|
| Method, decisions, open questions | `docs/algorithms.md` |
| Symbols and code names | `docs/notation.md` |
| Every experiment's settings, runs and headline results; the implementation checks | `docs/experiments.md` |
| Setup, data, how LeWM plans, how to run | `README.md`, `AGENTS.md` |
| Code | `src/pgcem/`; entry points `scripts/train_sac.py`, `scripts/eval_planner.py` |
| Configs | `configs/train_sac/{pusht,pusht_action_scale_q99,pusht_reward_distance_gamma090,pusht_reward_distance_gamma095}.yaml`; `configs/eval_planner/pusht_<method>[_q99\|_dist090\|_dist095][_clip][_goal50\|_goal75].yaml` |
| Trained agents | `outputs/train_sac/pusht/2026-12-04_01-41-10_307352` (c = max); `outputs/train_sac/pusht_action_scale_q99/2026-12-04_02-03-38_307468` (c = q99); `outputs/train_sac/pusht_reward_distance_gamma090/2026-12-12_22-10-07_311666` and `pusht_reward_distance_gamma095/2026-12-12_22-10-07_311667` (distance reward, seed 0); `pusht_reward_distance_gamma09{0,5}/2026-12-13_12-22-05_seed{1,2}` (distance reward, seeds 1 and 2, E15; on ROSIE account `grudzinskio` only) |
| Evaluation runs | `outputs/eval_planner/<config>/<timestamp>_<job>/metrics.json` |
| Results notebook and figures | `notebooks/results.ipynb`, `figures/*.pdf` |
| Planner diagnostic | `scripts/diagnose_planners.py`, `src/pgcem/evaluation/diagnostics.py`, `configs/diagnose_planners/pusht_goal{25,50,75}[_reward_distance].yaml`; runs in `outputs/diagnose_planners/<config>/<timestamp>_<job>/` (`report.txt`, `summary.json`, `plans.npz`) |
| Presentation figures | `figures/slides/`, made by the scripts in `outputs/slides/` |

The four seed-0 checkpoints listed in the README are committed. Other files under
`outputs/` are gitignored. E16–E23 runs are under `woodm` on ROSIE, E14 and E15 runs and the
seed 1–2 agents under `grudzinskio`, and earlier runs under the original developer’s home.
Use the shared figures and tables or rerun the configs if the raw files are unavailable.

## Practical notes

- Submit jobs as in `AGENTS.md` and add `--exclude=dh-node12`: that node kills a user's other jobs
  when one of them ends, which once cost 24 evaluation runs.
- Rerun the diagnostic for one goal distance (≈ 11 min on a T4; its simulator uses 16 CPUs):
  `sbatch -J diagnose_goal25 -c 16 --exclude=dh-node12 slurm/gpu.sbatch scripts/diagnose_planners.py --config-name=pusht_goal25`.
  The numbers above are the `report.txt` of runs `outputs/diagnose_planners/pusht_goal25/2026-12-12_20-45-54_311101`,
  `pusht_goal50/2026-12-12_20-45-56_311102` and `pusht_goal75/2026-12-12_20-45-56_311103`, and,
  for the distance-reward agents, jobs 311978–311980 in `outputs/diagnose_planners/pusht_goal*_reward_distance/`.
- `outputs/bench/compile_results.py` (not in the repo) tabulates every evaluation run into
  `outputs/bench/compiled_results.json`.
- Reading dataset pixels with h5py directly needs `import hdf5plugin` first.
- nbconvert is not installed. Run the notebook in Jupyter, or ask before adding a dependency.
