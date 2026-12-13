# Handoff: status, findings and next steps

Last updated 2026-12-12. For a developer taking the project over. `docs/algorithms.md` specifies
the method; this file says what happened when we ran it, why the agent-based methods lose to the
baseline, and what to try next. Symbols are as in `docs/notation.md`.

## Where things stand

- Every stub is implemented and checked, on `main` since 2026-12-12 (branch `integrate-main`).
  The checks and every experiment's settings, runs and results are in `docs/experiments.md`.
- The baseline matches upstream episode for episode (96% on upstream's protocol,
  `configs/eval_planner/pusht_baseline_upstream.yaml`). On our held-out test split it reaches
  0.876 at 25-step goals.
- Two SAC agents are trained, 3000 iterations each (≈ 4.5 h on one T4 with 8 CPUs: jobs 307352
  and 307468 took 4 h 27 min and 4 h 24 min): action scale c = max (9.836, the spec's choice) and
  c = q99 (3.011).
- Every evaluation in the spec has run: 5 seeds × 50 test episodes per method and goal distance,
  plus the compute sweep. Evaluation loads `checkpoint_best.pt` (decided 2026-12-12), and every
  agent result was re-run with it. For c = max that checkpoint is from iteration 1, essentially
  untrained; the trained (final) checkpoint's results are kept in `docs/experiments.md`.
- `integrate-main` merged Oliver's independent implementation of steps 1–4 (GitHub `main`,
  2026-12-12) into this code: the structure and validated code are kept, and his generic-h
  imagination, replay-buffer checks, h = 1 guards, action-scale measurement, evaluation checks and
  loading an agent's settings from its checkpoint are ported. The SAC agent's h stays 3; the code
  also runs h = 1.
- Headline: no agent-based method beats LeWM + CEM. Three causes are diagnosed below; none of them
  is the world model being wrong on the data it was trained on.

## Results

Success on the test split, 5 seeds × 50 episodes, N = 300, N_π = 15, `checkpoint_best.pt`, at
25 / 50 / 75-step goals. `docs/experiments.md` has the full tables (E3, E5, E6) with confidence
intervals, p-values and the final-checkpoint results.

| Method | c = max (best = iteration 1) | c = q99 (best = iteration 2550) |
|---|---|---|
| LeWM + CEM (no agent) | 0.876 / 0.444 / 0.188 | same |
| LeWM + SAC | 0.020 / 0.008 / 0.004 | 0.108 / 0.044 / 0.020 |
| Proposals only | 0.684 / 0.224 / 0.104 | 0.792 / 0.436 / 0.180 |
| Critic only | 0.768 / 0.356 / 0.172 | 0.228 / 0.144 / 0.060 |
| SAC-guided CEM | 0.600 / 0.192 / 0.084 | 0.216 / 0.124 / 0.036 |

- No agent-based method beats the baseline at any goal distance. q99 proposals only comes
  closest at 50 and 75-step goals (0.436 and 0.180 against 0.444 and 0.188, not significant).
- The c = max column is a nearly untrained agent. Its trained (final) checkpoint scores 0.152
  with critic only and 0.088 guided at 25 steps. That the untrained critic does better is itself
  evidence for finding 2 below.
- Compute sweep (c = max agent only): more policy proposals don't help, and no setting reaches
  the baseline at the same N. Planning takes ≈ 2.0 s per decision at N = 300 and ≈ 0.6 s at
  N = 75; SAC alone takes 0.01 s.

## Why the agent-based methods lose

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

### What is not the problem

- LeWM on in-data actions (above). Fine-tuning or unfreezing it is not needed unless plans must
  use actions outside the data, and keeping actions in range is cheaper.
- The latent cost as a guide to the task. Within a start, the real latent cost's Spearman
  correlation with the goal error (`State.goal_errors`: position / 20 + angle / (π/9)) is 0.79 /
  0.60 / 0.43 at 25 /
  50 / 75-step goals. Plans whose real cost is below 10 succeed 70% of the time at 25-step goals.
- The evaluation pipeline. Re-rendered frames encode like the dataset's (squared gap ≈ 0.4), and
  the expert's own 25-step plan succeeds every time.

## Decisions pending

These are listed, with their options, under "Open questions" in `docs/algorithms.md`: the action
scale c, the reward used for SAC and critic scoring (Eqs. 3 and 10), and clipping actions in every
planner. Each changes the method, so each needs the project owner's decision before it is coded.

## Recommended next experiments

1. **Clip actions in every planner (no retraining).** Clamp CEM's candidates and the policy's
   actions to ±3.0 (z-scored, the data's q99) through a new config field, then rerun the baseline
   and the q99 methods at 25 / 50 / 75-step goals with 5 seeds. It targets finding 3 and may lift
   the baseline at long goals, so it must be reported as a variant of every method. It costs the
   same as the existing evaluation grid.
2. **Retrain SAC with a reward whose value is highest at the goal.** Use r_t = −d(z_{t+1}, z_g)
   divided by a fixed scale (for example the median d(z_t, z_g) ≈ 270), γ = 0.9–0.95, and c = q99.
   Before evaluating, rerun the diagnostic with the new agent in its `agents` list: Q should now
   fall as the plan's end gets farther from the goal (a negative slope in section 3 of
   `report.txt`), and J's correlation with the real cost should match or beat −C's. Then rerun proposals only, critic only and guided CEM. One training
   run takes ≈ 4.5 h, plus ≈ 1 h on the first run under a new `$STABLEWM_HOME` to encode
   the dataset's latents.
3. **The compute-limited regime with the better agent.** Proposals should matter most when CEM has
   few samples: N ∈ {75, 150} and fewer iterations (I ∈ {5, 10}). Only the c = max agent has been
   swept so far.
4. **Optional: a second environment.** Two-Room (`swm/TwoRoom-v1`) has a wall with a doorway, so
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
| Configs | `configs/train_sac/{pusht,pusht_action_scale_q99}.yaml`; `configs/eval_planner/pusht_<method>[_q99][_goal50\|_goal75].yaml` |
| Trained agents | `outputs/train_sac/pusht/2026-12-04_01-41-10_307352` (c = max); `outputs/train_sac/pusht_action_scale_q99/2026-12-04_02-03-38_307468` (c = q99) |
| Evaluation runs | `outputs/eval_planner/<config>/<timestamp>_<job>/metrics.json` |
| Results notebook and figures | `notebooks/results.ipynb`, `figures/*.pdf` |
| Planner diagnostic | `scripts/diagnose_planners.py`, `src/pgcem/evaluation/diagnostics.py`, `configs/diagnose_planners/pusht_goal{25,50,75}.yaml`; runs in `outputs/diagnose_planners/<config>/<timestamp>_<job>/` (`report.txt`, `summary.json`, `plans.npz`) |
| Presentation figures | `figures/slides/`, made by the scripts in `outputs/slides/` |

`outputs/` is gitignored. The trained agents and every run directory, the diagnostic's included,
exist only on ROSIE under the original developer's home. Copy them, or rerun from the configs.

## Practical notes

- Submit jobs as in `AGENTS.md` and add `--exclude=dh-node12`: that node kills a user's other jobs
  when one of them ends, which once cost 24 evaluation runs.
- Rerun the diagnostic for one goal distance (≈ 11 min on a T4; its simulator uses 16 CPUs):
  `sbatch -J diagnose_goal25 -c 16 --exclude=dh-node12 slurm/gpu.sbatch scripts/diagnose_planners.py --config-name=pusht_goal25`.
  The numbers above are the `report.txt` of runs `outputs/diagnose_planners/pusht_goal25/2026-12-12_20-45-54_311101`,
  `pusht_goal50/2026-12-12_20-45-56_311102` and `pusht_goal75/2026-12-12_20-45-56_311103`.
- Reading dataset pixels with h5py directly needs `import hdf5plugin` first.
- nbconvert is not installed. Run the notebook in Jupyter, or ask before adding a dependency.
