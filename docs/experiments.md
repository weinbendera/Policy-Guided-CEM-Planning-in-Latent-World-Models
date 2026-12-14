# Experiments log

Every experiment run for this project: what it tested, the exact settings, where its runs are,
and its headline result. `docs/algorithms.md` specifies the method; `docs/handoff.md` interprets
the results and says what to try next.

- Add an entry when you run a new experiment: its configs and overrides, its Slurm jobs and run
  directories, and its headline numbers. Don't rewrite an old entry's results: when runs are
  superseded, say so and point to the new entry.
- Run directories are under `outputs/` (gitignored), on ROSIE in the account that ran them;
  each holds the resolved `config.yaml`, `metadata.json` (git commit, dirty flag, job id) and
  `metrics.json` or `metrics.csv`.
- Unless noted, success rates are means over 5 seeds (1–5) ± the 95% confidence half-width (Student's t, 4
  degrees of freedom); p is a paired t-test against LeWM + CEM by seed, since each seed
  evaluates every method on the same 50 test episodes (`pgcem.evaluation.statistics`).

## Shared settings

Every experiment below uses these unless its entry says otherwise.

| | Setting |
|---|---|
| Dataset | `pusht_expert_train` (18,685 expert episodes, 2,336,736 frames; 46 GB under `$STABLEWM_HOME/datasets`) |
| Split | By episode, split seed 0: 90% train, 5% validation, 5% test; the same in every config |
| World model | `quentinll/lewm-pusht`, frozen; 224 × 224 frames, latent D = 192, predictor context 3 latents |
| Actions | Primitive actions are 2-D; one action block = 5 env steps, A = 10; z-scored with the dataset's `StandardScaler` |
| Evaluation | 50 test-split episodes per seed; the goal is the state 25, 50 or 75 env steps later in the same episode; budget 2 × the goal offset; success by `PushT.eval_state` (agent and block positions within 20 px, block angle within π/9) |
| CEM | H = 5 blocks (25 env steps), all 5 executed before replanning; N = 300, K = 30, I = 30, σ₀ = 1; warm start on (no effect, since nothing of the plan is left over); one environment planned at a time (`batch_size` 1); predictor starts from the newest latent (`context_size` 1) |
| Guided CEM | N_π = 15 policy proposals, drawn once per plan and kept every iteration; J uses γ = 0.99 and a policy-sampled a_{t+H} |
| Hardware | One Tesla T4 per job (`teaching` partition), 8 CPUs |

## E1. Reproducing upstream LeWM + CEM

- **Date, jobs:** 2026-12-03/04. `lewm/eval.py` (jobs 307262, 307264) and our pipeline on
  upstream's protocol, `configs/eval_planner/pusht_baseline_upstream.yaml`, seed 42, every
  episode (job 307307, `outputs/eval_planner/pusht_baseline_upstream/2026-12-04_00-50-09_307307`).
- **Result:** 0.96, the same episodes and the same outcome episode for episode as `lewm/eval.py`.
  The LeWM paper reports 96.0 ± 2.83% (LeWM Table 5); its ± is over 3 training seeds of the
  model, on those same 50 episodes.
- **Other draws of 50 episodes (2026-12-12):** the same protocol with seeds 1–5 (jobs
  311992–311996) gives 0.80 / 0.84 / 0.94 / 0.82 / 0.84, i.e. 0.848 ± 0.067. Seed 42's draw is
  a favourable one. The test-split baseline (E3: 0.876 ± 0.041; seeds 0.84–0.90) is in line with
  it, so the held-out episodes are not harder.

## E2. Implementation checks

| Check | Result |
|---|---|
| `world_model.rollout_latents` against `LeWM.rollout` | Equal to within 2e-6 |
| Eq. 3 reward toward a later frame of the same expert episode | Positive on 81% of transitions |
| Action scale c: largest \|z-scored action\| (`data.normalized_action_scale`, quantile 1) | 9.836 |
| Its 99th percentile (quantile 0.99) | 3.011 |
| SAC sizing run (job 307271, cancelled after 400 iterations) | Set 256 starts and 256 updates per iteration, 3000 iterations |
| A run killed mid-way resumes from its checkpoint | Not recorded |
| `integrate-main` ports (2026-12-12): imagination and `load_action_history` against the previous code at h = 3 | Bit-identical; h = 1 also runs |
| Latent-cache check (2026-12-12) | The Push-T cache matches re-encoded frames (largest relative error 3e-13); corrupted and truncated copies are rejected |
| Seeding (2026-12-12): two 2-iteration runs with seed 7 | Identical weights (88 tensors) |

## E3. LeWM + CEM on the test split

- **Date, configs, jobs:** 2026-12-04. `configs/eval_planner/pusht_baseline[_goal50|_goal75].yaml`,
  seeds 1–5; the compute sweep overrides `cem.num_samples`. Jobs 307308–307332.

| Goal offset | N | Success | Planning time per decision |
|---|---|---|---|
| 25 | 300 | 0.876 ± 0.041 | 1.94 s |
| 50 | 300 | 0.444 ± 0.057 | 1.95 s |
| 75 | 300 | 0.188 ± 0.048 | 1.95 s |
| 25 | 150 | 0.856 ± 0.057 | 1.06 s |
| 25 | 75 | 0.800 ± 0.074 | 0.58 s |

## E4. SAC trained in imagination

- **Date, configs, jobs:** 2026-12-04. `configs/train_sac/pusht.yaml` (c = max, job 307352,
  `outputs/train_sac/pusht/2026-12-04_01-41-10_307352`) and
  `configs/train_sac/pusht_action_scale_q99.yaml` (c = q99, job 307468,
  `outputs/train_sac/pusht_action_scale_q99/2026-12-04_02-03-38_307468`). They differ only in c.

| Setting | Value |
|---|---|
| Agent input | Latent history h = 3 and goal latent z_g |
| Reward | Eq. 3, latent progress toward z_g |
| Action scale c | 9.836 (max) or 3.011 (q99) |
| Policy and critics | MLPs, 2 hidden layers of 256; log σ clamped to [−5, 2] |
| γ, τ, learning rate, batch | 0.99 per block, 0.005, 3e-4 for every network, 256 |
| Temperature | Tuned by Eq. 8 from α = 1, target entropy −A = −10 |
| Replay buffer | 1,000,000 transitions |
| Per iteration | 256 start states, 10 imagined blocks each (2,560 transitions), then 256 updates |
| Iterations | 3000 (768,000 gradient steps) |
| Hindsight goals | Δ ~ U[5, 75] env steps later in the same episode |
| Start states | Cached latents of every dataset frame (`$STABLEWM_HOME/latents`, 1.8 GB) |
| Validation | Every 50 iterations: 20 validation-split episodes, the agent acting alone, 25-step goals |
| Checkpoints | `checkpoint_final.pt`; `checkpoint_best.pt` by validation success rate |
| Wall time | 4 h 27 min (c = max), 4 h 24 min (q99) |

| Agent | Validation success | Best checkpoint |
|---|---|---|
| c = max | 0.05 at iteration 1, then 0–0.05; position error ≈ 800–1800 | Iteration 1 (0.05): essentially untrained |
| c = q99 | Rises to 0.10–0.25 after iteration 2000; position error ≈ 150–350 | Iteration 2550 (0.25) |

- **Finding:** with c = max the policy saturates at ±c by iteration 200 (median |a| 9.8 against
  the expert's 0.56) and exploits LeWM. Its predicted latents shrink toward the origin, which
  LeWM scores as progress, while the real agent leaves the arena.

## E5. Agent-guided planning: every method, both agents

- **Date, configs, jobs:** `configs/eval_planner/pusht_<method>[_q99][_goal50|_goal75].yaml`,
  seeds 1–5.
  - 2026-12-04 with `checkpoint_final.pt`: jobs 307353–307658, now in
    `outputs/superseded/eval_planner_checkpoint_final/`.
  - 2026-12-12 with `checkpoint_best.pt`: jobs 311476–311645, in `outputs/eval_planner/`. These
    are the current results.
- **Caveat:** the c = max agent's best checkpoint is from iteration 1 (E4), so its
  best-checkpoint rows measure a nearly untrained agent, not the trained one.

Success at N = 300 and N_π = 15. The p-value is against LeWM + CEM at the same goal offset
(0.876 / 0.444 / 0.188, E3).

| Method | Agent | Checkpoint | 25-step goals | 50-step goals | 75-step goals |
|---|---|---|---|---|---|
| LeWM + SAC | c = max | final | 0.020 ± 0.018 (p = 2e-6) | 0.004 ± 0.011 (p = 3e-5) | 0.000 ± 0.000 (p = 4e-4) |
| | | best | 0.020 ± 0.035 (p = 2e-7) | 0.008 ± 0.014 (p = 2e-5) | 0.004 ± 0.011 (p = 2e-4) |
| | q99 | final | 0.108 ± 0.057 (p = 3e-6) | 0.028 ± 0.014 (p = 2e-5) | 0.012 ± 0.022 (p = 0.001) |
| | | best | 0.108 ± 0.067 (p = 6e-6) | 0.044 ± 0.037 (p = 9e-6) | 0.020 ± 0.030 (p = 0.001) |
| Proposals only | c = max | final | 0.504 ± 0.044 (p = 9e-5) | 0.160 ± 0.084 (p = 2e-4) | 0.088 ± 0.054 (p = 0.006) |
| | | best | 0.684 ± 0.041 (p = 3e-4) | 0.224 ± 0.057 (p = 3e-4) | 0.104 ± 0.064 (p = 0.015) |
| | q99 | final | 0.812 ± 0.074 (p = 0.02) | 0.400 ± 0.035 (p = 0.02) | 0.232 ± 0.100 (p = 0.13) |
| | | best | 0.792 ± 0.051 (p = 0.008) | 0.436 ± 0.067 (p = 0.65) | 0.180 ± 0.107 (p = 0.81) |
| Critic only | c = max | final | 0.152 ± 0.067 (p = 7e-7) | 0.048 ± 0.042 (p = 2e-4) | 0.008 ± 0.014 (p = 4e-4) |
| | | best | 0.768 ± 0.094 (p = 0.067) | 0.356 ± 0.037 (p = 0.006) | 0.172 ± 0.115 (p = 0.67) |
| | q99 | final | 0.240 ± 0.112 (p = 6e-5) | 0.116 ± 0.032 (p = 3e-4) | 0.060 ± 0.053 (p = 0.006) |
| | | best | 0.228 ± 0.067 (p = 2e-6) | 0.144 ± 0.054 (p = 6e-5) | 0.060 ± 0.035 (p = 0.001) |
| SAC-guided CEM | c = max | final | 0.088 ± 0.042 (p = 8e-7) | 0.036 ± 0.021 (p = 5e-5) | 0.012 ± 0.033 (p = 0.002) |
| | | best | 0.600 ± 0.104 (p = 0.003) | 0.192 ± 0.072 (p = 0.002) | 0.084 ± 0.075 (p = 0.02) |
| | q99 | final | 0.224 ± 0.064 (p = 4e-6) | 0.136 ± 0.067 (p = 0.002) | 0.072 ± 0.033 (p = 0.002) |
| | | best | 0.216 ± 0.081 (p = 3e-5) | 0.124 ± 0.067 (p = 8e-6) | 0.036 ± 0.027 (p = 1e-4) |

- **Headline:** no agent-based method beats LeWM + CEM at any goal distance, with either
  checkpoint. The closest are q99 proposals only at 50 and 75-step goals (0.436 and 0.180, not
  significantly different from 0.444 and 0.188).
- **Critic scoring:** with a trained critic, scoring by J is far worse than the baseline cost:
  0.228 vs 0.876 for q99 at 25 steps. The nearly untrained c = max critic (iteration 1) loses much
  less (0.768), as E7 explains.

## E6. Compute sweep: c = max agent, 25-step goals

Same configs and jobs as E5, overriding `cem.num_samples` and `cem.num_policy_samples`. The
p-value is against LeWM + CEM with the same N (E3).

| Method | N | N_π | Final checkpoint | Best checkpoint (iteration 1) |
|---|---|---|---|---|
| Proposals only | 75 | 15 | 0.252 ± 0.074 (p = 3e-4) | 0.372 ± 0.060 (p = 2e-5) |
| | 150 | 15 | 0.408 ± 0.045 (p = 1e-4) | 0.528 ± 0.054 (p = 3e-4) |
| | 300 | 15 | 0.504 ± 0.044 (p = 9e-5) | 0.684 ± 0.041 (p = 3e-4) |
| | 300 | 30 | 0.492 ± 0.028 (p = 9e-6) | 0.632 ± 0.045 (p = 3e-4) |
| | 300 | 75 | 0.452 ± 0.022 (p = 3e-6) | 0.488 ± 0.045 (p = 4e-5) |
| Critic only | 75 | 0 | 0.128 ± 0.054 (p = 1e-5) | 0.736 ± 0.098 (p = 0.22) |
| | 150 | 0 | 0.144 ± 0.069 (p = 4e-6) | 0.776 ± 0.062 (p = 0.016) |
| SAC-guided CEM | 75 | 15 | 0.048 ± 0.045 (p = 9e-7) | 0.332 ± 0.045 (p = 2e-5) |
| | 150 | 15 | 0.088 ± 0.051 (p = 6e-7) | 0.464 ± 0.085 (p = 4e-4) |
| | 300 | 30 | 0.108 ± 0.045 (p = 4e-7) | 0.536 ± 0.048 (p = 2e-4) |
| | 300 | 75 | 0.088 ± 0.057 (p = 5e-7) | 0.452 ± 0.078 (p = 1e-4) |

- **Headline:** more policy proposals don't help (N_π = 75 is worst), and no setting reaches the
  baseline at the same N. The q99 agent has not been swept yet.

## E7. Planner diagnostic

- **Purpose:** where plans go wrong, judged against the real simulator. Not a reported result.
- **Script and configs:** `scripts/diagnose_planners.py`,
  `configs/diagnose_planners/pusht_goal{25,50,75}.yaml`. 50 test starts, seed 1, 232 plans per
  start. Every plan is predicted by LeWM, scored by C and by J with both agents, and executed in
  the simulator with its frames encoded.
- **Runs:**
  - With `checkpoint_final.pt`: jobs 311101–311103 (2026-12-12). The prototype it replaced is in
    `outputs/superseded/diagnostics_prototype_2026-12-12/`.
  - With `checkpoint_best.pt`: jobs 311646–311648.

| Quantity | 25 steps | 50 steps | 75 steps |
|---|---|---|---|
| Spearman with the real latent cost, −C (final-checkpoint runs) | 0.81 | 0.72 | 0.60 |
| Spearman with the real latent cost, J (q99, final) | 0.28 | 0.31 | 0.20 |
| Spearman with the real latent cost, γ^H min(Q₁, Q₂) alone (q99, final) | −0.78 | −0.64 | −0.56 |
| Slope of Q against the plan end's distance to the goal (q99 / c = max, final) | 0.84 / 0.98 | 0.89 / 0.98 | 0.89 / 0.96 |
| Same slope, c = max best checkpoint (iteration 1) | 0.02 | 0.02 | 0.06 |
| J (c = max, best) vs −C, Spearman | 0.82 vs 0.83 | 0.74 vs 0.75 | 0.68 vs 0.69 |
| Plan chosen from the pool succeeds within 25 steps: by −C / by J (q99, final) | 0.64 / 0.04 | 0.18 / 0.00 | 0.10 / 0.00 |
| Baseline CEM's plan: largest \|a\| (z-scored; data q99 = 3.0) | 2.3 | 3.5 | 6.2 |
| Baseline CEM's plan: squared error of ẑ_{t+5} (expert's: 5–6) | 15 | 66 | 93 |
| Baseline CEM's plan: predicted − real cost | −10 | −75 | −122 |

- **Headline:** the progress reward telescopes, so a trained critic learns value ≈ distance to
  the goal, and J cancels the plan's own progress. The iteration-1 critic hasn't learned that
  yet, so J ranks plans like −C, which is why that checkpoint scores better in E5.
- **Second finding:** at long goals, CEM itself drives LeWM out of its data with large actions
  and over-predicts progress.

## E8. Training speed

- **Date, scripts:** 2026-12-12; benchmark scripts in `outputs/bench/` (not in the repo).

| Measurement | Result |
|---|---|
| One SAC update (q99 config), T4 / V100 (`dgx`) | 18.4 ms / 9.4 ms, i.e. ≈ 4.0 h / 2.0 h of updates per run |
| Per-update GPU→CPU metric copy removed | No change: the update is host-bound |
| Profile of one T4 update | ≈ 554 CUDA kernels, 8.5 ms of GPU time in 19 ms |
| `dgxh100` (H100) nodes | The project `.venv`'s interpreter path doesn't exist there |
| Start states per iteration, 512 frames: read + transform + encode vs cached latents | 44 s vs 0.14 ms |

## E9. Action clipping in CEM

- **Purpose:** test whether keeping CEM inside the data's action range (E7's second finding)
  helps, for the baseline and the q99 agent's CEM methods. No retraining.
- **Date, configs, jobs:** started 2026-12-12.
  `configs/eval_planner/pusht_baseline_clip[_goal50|_goal75].yaml` and
  `pusht_{proposals_only,critic_only,guided_cem}_q99_clip[_goal50|_goal75].yaml`: their
  unclipped configs with `cem.action_clip: 3.011`. Seeds 1–5; jobs 311668–311727.
- **Results (2026-12-13):** success at N = 300, `checkpoint_best.pt`. The first p is against the same
  method unclipped (E3, E5), the second against unclipped LeWM + CEM.

| Method | 25-step goals | 50-step goals | 75-step goals |
|---|---|---|---|
| LeWM + CEM, clipped | 0.872 ± 0.022 (p = 0.75) | 0.424 ± 0.085 (p = 0.41) | 0.184 ± 0.062 (p = 0.83) |
| Proposals only, q99, clipped | 0.796 ± 0.083 (p = 0.91; 0.02) | 0.432 ± 0.051 (p = 0.62; 0.43) | 0.228 ± 0.089 (p = 0.11; 0.22) |
| Critic only, q99, clipped | 0.232 ± 0.080 (p = 0.80; 3e-6) | 0.128 ± 0.054 (p = 0.24; 5e-5) | 0.072 ± 0.022 (p = 0.31; 0.001) |
| SAC-guided CEM, q99, clipped | 0.236 ± 0.064 (p = 0.39; 4e-6) | 0.144 ± 0.032 (p = 0.51; 2e-4) | 0.080 ± 0.046 (p = 0.04; 0.003) |

- **Headline:** clipping changes nothing that matters. The baseline is the same at every goal
  distance (p ≥ 0.41), so CEM's large actions at long goals (E7) are a symptom, not what limits it.
  The one p below 0.05 (guided CEM at 75-step goals, 0.036 → 0.080) is one of 12 tests.

## E10. SAC with the distance reward (Eq. 11)

- **Purpose:** test the fix for E7's main finding. With Eq. 11 the critic's value should fall as
  a plan ends farther from the goal, so J ranks plans at least as well as −C.
- **Training, started 2026-12-12:**
  - `configs/train_sac/pusht_reward_distance_gamma090.yaml` (job 311666,
    `outputs/train_sac/pusht_reward_distance_gamma090/2026-12-12_22-10-07_311666`).
  - `pusht_reward_distance_gamma095.yaml` (job 311667,
    `outputs/train_sac/pusht_reward_distance_gamma095/2026-12-12_22-10-07_311667`).
  - Both on one V100 each (`dgx` partition).
  - Identical to E4's q99 agent except the reward (Eq. 11, s = 270) and γ (0.9 or 0.95).
- **Evaluation:** `configs/eval_planner/pusht_<method>_dist{090,095}[_goal50|_goal75].yaml`,
  every method, seeds 1–5, `checkpoint_best.pt`. The 120 jobs are in 311778–311977,
  interleaved with E11's, and start when their training succeeds.
- **Diagnostic:** `configs/diagnose_planners/pusht_goal{25,50,75}_reward_distance.yaml`, the q99
  agent and both new agents (jobs 311978–311980).

Training (2026-12-12/13, one V100 each):

| Agent | Wall time | Validation success after iteration 1000 | Best checkpoint |
|---|---|---|---|
| q99, progress reward (E4, for comparison) | 4 h 24 min (T4) | 0.00–0.25, mean 0.09 | Iteration 2550 (0.25) |
| Distance reward, γ = 0.9 | 2 h 22 min | 0.15–0.50, mean 0.34 | Iteration 1900 (0.50) |
| Distance reward, γ = 0.95 | 2 h 03 min | 0.15–0.50, mean 0.31 | Iteration 2200 (0.50) |

Evaluation (2026-12-13), N = 300, N_π = 15, `checkpoint_best.pt`. p is against LeWM + CEM at the
same goal distance (0.876 / 0.444 / 0.188, E3); **bold** marks a method above the baseline.

| Method | Agent | 25-step goals | 50-step goals | 75-step goals |
|---|---|---|---|---|
| LeWM + SAC | γ = 0.9 | 0.408 ± 0.097 (p = 2e-4) | 0.300 ± 0.084 (p = 0.02) | **0.312 ± 0.038** (p = 0.01) |
| | γ = 0.95 | 0.360 ± 0.058 (p = 1e-4) | 0.264 ± 0.085 (p = 0.006) | **0.304 ± 0.077** (p = 0.05) |
| Proposals only | γ = 0.9 | 0.652 ± 0.091 (p = 0.002) | 0.416 ± 0.059 (p = 0.28) | **0.380 ± 0.104** (p = 0.01) |
| | γ = 0.95 | 0.724 ± 0.041 (p = 0.002) | 0.420 ± 0.066 (p = 0.18) | **0.312 ± 0.080** (p = 0.003) |
| Critic only | γ = 0.9 | 0.724 ± 0.041 (p = 0.004) | 0.436 ± 0.087 (p = 0.87) | **0.436 ± 0.097** (p = 0.004) |
| | γ = 0.95 | 0.680 ± 0.063 (p = 0.004) | 0.468 ± 0.085 (p = 0.18) | **0.480 ± 0.046** (p = 1e-4) |
| SAC-guided CEM | γ = 0.9 | 0.648 ± 0.084 (p = 0.002) | 0.364 ± 0.048 (p = 0.05) | **0.384 ± 0.059** (p = 0.002) |
| | γ = 0.95 | 0.620 ± 0.101 (p = 0.004) | 0.356 ± 0.064 (p = 0.002) | **0.360 ± 0.056** (p = 0.003) |

- **Headline:** at 75-step goals every method with either new agent beats LeWM + CEM, by 2.3× at
  best (critic only, γ = 0.95: 0.480 vs 0.188). With a Bonferroni correction over those 8 tests,
  critic only and guided CEM (both agents) and proposals only (γ = 0.95) stay below 0.05. At
  50-step goals none is better (critic only, γ = 0.95, 0.468 vs 0.444, p = 0.18); at 25-step goals
  every one is worse (best 0.724 vs 0.876).
- **Against the progress-reward agent (q99, E5):** 20 of the 24 method × agent × goal results are
  higher (p ≤ 0.04). The exceptions are proposals only at 25-step goals, where both new agents are
  worse (0.652 / 0.724 vs 0.792, p = 0.004 / 0.02), and at 50-step goals (no difference, p = 0.2).
  Critic only at 25-step goals goes from 0.228 to 0.724 (p = 1e-4).
- **γ = 0.9 vs 0.95:** no difference that holds up (one p below 0.05 out of 12).
- **Diagnostic** (jobs 311978–311980; same 50 starts per goal as E7, 251 plans per start):

| Quantity | 25 steps | 50 steps | 75 steps |
|---|---|---|---|
| Slope of Q against the plan end's distance to the goal: q99 / γ = 0.9 / γ = 0.95 | +0.84 / −0.009 / −0.012 | +0.85 / −0.011 / −0.014 | +0.87 / −0.008 / −0.009 |
| R² of that fit: γ = 0.9 / γ = 0.95 | 0.66 / 0.53 | 0.66 / 0.50 | 0.28 / 0.16 |
| Spearman with the real latent cost: −C / J q99 / J γ = 0.9 / J γ = 0.95 | 0.81 / 0.34 / 0.60 / 0.58 | 0.72 / 0.44 / 0.54 / 0.47 | 0.63 / 0.39 / 0.40 / 0.27 |
| Spearman of the score with LeWM's optimism (predicted − real cost): −C / Q γ = 0.9 / J γ = 0.9 | −0.21 / −0.20 / −0.22 | −0.53 / −0.35 / −0.42 | −0.73 / −0.26 / −0.46 |
| Largest \|a\| in the CEM plan: baseline / critic only γ = 0.9 / γ = 0.95 | 2.3 / 3.6 / 3.0 | 4.0 / 4.2 / 3.8 | 6.0 / 5.0 / 4.0 |
| Predicted − real cost of that plan: baseline / critic only γ = 0.9 / γ = 0.95 | −12 / −20 / −14 | −72 / −51 / −40 | −103 / −61 / −29 |

- The new critics' value falls as a plan ends farther from the goal, where the progress critic's
  rose, so J no longer cancels a plan's progress (E7). J still ranks single 25-step plans by their
  real latent cost worse than −C, because it also rewards being close to the goal partway through
  the plan.
- At long goals −C prefers the plans LeWM is most over-optimistic about (Spearman −0.73), and the
  new Q much less so (−0.26). At 75-step goals critic-scored CEM's plans use smaller actions than
  the baseline's and are predicted less optimistically. That is consistent with critic scoring winning at 75-step goals, though the
  diagnostic doesn't prove it is the cause: it scores one open-loop plan, not the closed loop.
- `report.txt` in these runs also prints "J's weight on the end distance 1 − γ^H·slope" for the
  distance-reward agents. That formula holds only for Eq. 3; since 2026-12-13 the report omits
  it for Eq. 11 agents.

## E11. Low-compute CEM

- **Purpose:** test where policy proposals should help most, with too few samples or
  iterations for CEM alone. E6 swept only the c = max agent.
- **Configs:** the 25-step configs with `cem.num_samples` = 75 or 150 (I = 30), or
  `cem.num_iterations` = 5 or 10 (N = 300). Seeds 1–5.
- **Runs:**
  - The baseline: I only, since E3 has N.
  - The q99 agent's proposals only and guided CEM: jobs 311728–311777.
  - Both distance-reward agents: within 311778–311977, after their training.
- **Results (2026-12-13):** 25-step goals. p is against LeWM + CEM with the same N and I (E3 for
  N = 75 and 150). Planning time per decision is ≈ 0.35 s at I = 5, 0.67 s at I = 10, 0.62 s at
  N = 75 and 1.1 s at N = 150, for every method.

| Method | Agent | N = 75 | N = 150 | I = 5 | I = 10 |
|---|---|---|---|---|---|
| LeWM + CEM | | 0.800 ± 0.074 | 0.856 ± 0.057 | 0.672 ± 0.080 | 0.848 ± 0.042 |
| Proposals only | q99 | 0.536 ± 0.054 (p = 0.001) | 0.684 ± 0.087 (p = 0.001) | 0.620 ± 0.084 (p = 4e-4) | 0.764 ± 0.098 (p = 0.06) |
| | γ = 0.9 | 0.580 ± 0.111 (p = 0.006) | 0.668 ± 0.094 (p = 0.004) | 0.600 ± 0.091 (p = 0.11) | 0.628 ± 0.062 (p = 6e-5) |
| | γ = 0.95 | 0.556 ± 0.088 (p = 0.003) | 0.676 ± 0.104 (p = 0.01) | 0.644 ± 0.059 (p = 0.37) | 0.684 ± 0.094 (p = 0.003) |
| SAC-guided CEM | q99 | 0.188 ± 0.080 (p = 5e-7) | 0.176 ± 0.044 (p = 1e-5) | 0.156 ± 0.085 (p = 4e-4) | 0.224 ± 0.107 (p = 5e-5) |
| | γ = 0.9 | 0.564 ± 0.079 (p = 4e-5) | 0.620 ± 0.084 (p = 0.002) | 0.548 ± 0.062 (p = 0.002) | 0.620 ± 0.119 (p = 0.003) |
| | γ = 0.95 | 0.516 ± 0.069 (p = 0.002) | 0.596 ± 0.079 (p = 5e-4) | 0.452 ± 0.054 (p = 0.001) | 0.576 ± 0.110 (p = 6e-4) |

- **Headline:** policy proposals don't let CEM spend less. At 25-step goals no agent-based method
  matches the baseline at any budget; the closest are the new agents' proposals at I = 5 (0.600
  and 0.644 vs 0.672, not significant). Only 25-step goals were swept, where the baseline is
  strongest; the low-compute regime at 75-step goals, where the new agents win, is untested.

## E12. Low-compute CEM at every goal distance: N = 50

- **Purpose:** test whether the agent lets CEM run on a small budget at the goal distances where
  it helps. E11 swept only 25-step goals. The question asked was N = 50 with N_π = 15 or 25.
- **Configs:** `pusht_baseline{,_goal50,_goal75}.yaml` and the γ = 0.9 distance-reward agent's
  `pusht_{critic_only,proposals_only,guided_cem}_dist090{,_goal50,_goal75}.yaml`, overriding
  `cem.num_samples=50 cem.num_elites=5 cem.num_policy_samples=0|15|25`. K = 5 keeps upstream's
  K/N = 10% (E6 and E11 kept K = 30 at N = 75 and 150). I = 30. Seeds 1–5.
- **Runs:** jobs 312102–312191 (teaching partition, commit ffcc73f), each in its config's folder
  beside the N = 300 runs.
- **Results (2026-12-13):** p is against LeWM + CEM at N = 50, paired by seed. The N = 300 row
  repeats E3 for comparison. Planning takes ≈ 0.55 s per decision at N = 50 for every method
  (0.52 s for the baseline to 0.60 s for guided CEM), against ≈ 1.95 s at N = 300.

| Method | N | N_π | 25-step goals | 50-step goals | 75-step goals |
|---|---|---|---|---|---|
| LeWM + CEM | 300 | 0 | 0.876 ± 0.041 | 0.444 ± 0.057 | 0.188 ± 0.048 |
| LeWM + CEM | 50 | 0 | 0.784 ± 0.059 | 0.332 ± 0.062 | 0.136 ± 0.098 |
| Critic only | 50 | 0 | 0.688 ± 0.102 (p = 0.035) | 0.452 ± 0.051 (p = 0.012) | 0.352 ± 0.100 (p = 3e-5) |
| Proposals only | 50 | 15 | 0.580 ± 0.050 (p = 0.002) | 0.296 ± 0.069 (p = 0.34) | 0.280 ± 0.072 (p = 8e-4) |
| | 50 | 25 | 0.544 ± 0.079 (p = 5e-4) | 0.296 ± 0.069 (p = 0.48) | 0.260 ± 0.072 (p = 0.011) |
| SAC-guided CEM | 50 | 15 | 0.540 ± 0.030 (p = 8e-5) | 0.296 ± 0.090 (p = 0.45) | 0.280 ± 0.074 (p = 0.014) |
| | 50 | 25 | 0.516 ± 0.054 (p = 4e-5) | 0.292 ± 0.048 (p = 0.047) | 0.244 ± 0.085 (p = 0.067) |

- Against LeWM + CEM at N = 300: critic only at N = 50 ties it at 50-step goals (0.452 vs 0.444,
  p = 0.62) and beats it at 75 (0.352 vs 0.188, p = 0.007); proposals only (N_π = 15) beats it
  at 75 (0.280, p = 0.013). Critic only loses little from N = 300 to N = 50 (p = 0.49 / 0.75 /
  0.15 at 25 / 50 / 75 steps).
- Adding proposals to critic scoring lowers success at N = 50 (guided, N_π = 15, against critic
  only: p = 0.013 / 0.006 / 0.09). N_π = 25 is never better than 15 (p ≥ 0.19).
- **Headline:** at 75-step goals, every agent-based method at N = 50 beats LeWM + CEM at N = 50,
  and critic only beats LeWM + CEM at N = 300 with about a quarter of its planning time. At
  50-step goals only critic scoring helps; at 25-step goals nothing does. The gain comes from
  the critic, not from the actor's proposals.

## E13. Budget × actor-share sweep at every goal distance

- **Purpose:** map where the agent helps CEM as the budget shrinks: every CEM method at five
  budgets, with the actor providing 10%, 30% or 50% of the candidates, at 25, 50 and 75-step
  goals. Extends E12 (N = 50) to N ∈ {30, 50, 100, 150, 300}.
- **Configs:** `pusht_baseline{,_goal50,_goal75}.yaml` and the γ = 0.9 agent's
  `pusht_{critic_only,proposals_only,guided_cem}_dist090{,_goal50,_goal75}.yaml`, overriding
  `cem.num_samples=N cem.num_elites=N/10 cem.num_policy_samples=N_π`. N_π = 0 for the baseline
  and critic only; N_π ∈ {10, 30, 50}% of N (3/9/15, 5/15/25, 10/30/50, 15/45/75, 30/90/150) for
  proposals only and guided CEM. I = 30. Seeds 1–5. Settings E3, E10 and E12 already ran are
  reused (N = 300 with N_π = 0; every N = 50 setting except N_π = 5).
- **Runs:** jobs 312207–312686 (teaching partition, commit ffcc73f), each in its config's
  folder beside the earlier runs. `plotting.success_rate_table` keeps K, H and blocks executed
  in its key, so the N = 150 runs here (K = 15) don't merge with E3's and E11's (K = 30).
- **Reproducibility check (2026-12-13):** three reruns of E12's proposals-only N = 50, seed 1
  gave 0.62, 0.62 and 0.60 (E12: 0.62); the 0.60 run differs in 3 of 50 episodes. A seed
  reproduces to within a few episodes, not bit-for-bit (GPU nondeterminism).
- **Results (2026-12-13):** success (%) as mean ± 95% CI; p is against LeWM + CEM at the same N,
  paired by seed. Proposals and guided CEM use N_π = 30% of N here (9, 15, 30, 45, 90). Planning
  takes ≈ 0.55 s per decision at N = 30 and 50 (fixed overhead dominates below N ≈ 50), 0.76 s at
  100, 1.1 s at 150 and 2.0 s at 300, for every method. Every row has seeds 1–5; all numbers are
  in `outputs/slides/sweep_results.csv` (written by `outputs/slides/budget_figures.py`).

| Goal | Method | N = 30 | N = 50 | N = 100 | N = 150 | N = 300 |
|---|---|---|---|---|---|---|
| 25 | LeWM + CEM | 65 ± 5 | 78 ± 6 | 85 ± 6 | 84 ± 8 | 88 ± 4 |
| | Critic only | 64 ± 7 (0.7) | 69 ± 10 (0.03) | 74 ± 4 (8e-4) | 76 ± 1 (0.06) | 72 ± 4 (0.004) |
| | Proposals only | 55 ± 6 (0.001) | 58 ± 5 (0.002) | 57 ± 10 (9e-4) | 56 ± 6 (8e-4) | 59 ± 10 (0.001) |
| | SAC-guided CEM | 52 ± 3 (0.001) | 54 ± 3 (8e-5) | 60 ± 4 (2e-4) | 60 ± 5 (5e-4) | 62 ± 4 (4e-4) |
| 50 | LeWM + CEM | 30 ± 9 | 33 ± 6 | 37 ± 8 | 41 ± 8 | 44 ± 6 |
| | Critic only | 40 ± 5 (0.03) | 45 ± 5 (0.01) | 44 ± 7 (0.2) | 46 ± 6 (0.3) | 44 ± 9 (0.9) |
| | Proposals only | 30 ± 8 (1) | 30 ± 7 (0.3) | 31 ± 5 (0.3) | 32 ± 5 (0.07) | 33 ± 7 (0.04) |
| | SAC-guided CEM | 28 ± 5 (0.7) | 30 ± 9 (0.4) | 34 ± 6 (0.3) | 35 ± 4 (0.2) | 34 ± 7 (0.05) |
| 75 | LeWM + CEM | 14 ± 6 | 14 ± 10 | 20 ± 7 | 18 ± 9 | 19 ± 5 |
| | Critic only | 36 ± 7 (0.001) | 35 ± 10 (3e-5) | 38 ± 11 (0.01) | 36 ± 13 (0.02) | 44 ± 10 (0.004) |
| | Proposals only | 24 ± 12 (0.07) | 28 ± 7 (8e-4) | 26 ± 8 (0.09) | 24 ± 6 (0.1) | 25 ± 7 (0.03) |
| | SAC-guided CEM | 23 ± 7 (0.07) | 28 ± 7 (0.01) | 25 ± 9 (0.1) | 31 ± 10 (0.002) | 27 ± 7 (0.06) |

  Actor-proposal count at N = 300 (p against LeWM + CEM at N = 300; N_π = 0 is LeWM + CEM for
  proposals only and critic only for guided CEM; N_π = 15 is E10):

| Goal | Method | N_π = 0 | 15 | 30 | 90 | 150 |
|---|---|---|---|---|---|---|
| 25 | Proposals only | 88 ± 4 | 65 ± 9 (0.002) | 59 ± 13 (0.002) | 59 ± 10 (0.001) | 56 ± 4 (7e-5) |
| | SAC-guided CEM | 72 ± 4 (0.004) | 65 ± 8 (0.002) | 62 ± 6 (3e-4) | 62 ± 4 (4e-4) | 60 ± 4 (3e-6) |
| 50 | Proposals only | 44 ± 6 | 42 ± 6 (0.3) | 33 ± 3 (0.006) | 33 ± 7 (0.04) | 32 ± 2 (0.01) |
| | SAC-guided CEM | 44 ± 9 (0.9) | 36 ± 5 (0.05) | 39 ± 5 (0.1) | 34 ± 7 (0.05) | 36 ± 8 (0.1) |
| 75 | Proposals only | 19 ± 5 | 38 ± 10 (0.01) | 29 ± 9 (0.07) | 25 ± 7 (0.03) | 24 ± 10 (0.3) |
| | SAC-guided CEM | 44 ± 10 (0.004) | 38 ± 6 (0.002) | 34 ± 5 (0.005) | 27 ± 7 (0.06) | 25 ± 10 (0.3) |

- **Headline:** critic scoring is the addition that helps, and where it helps depends on goal
  distance. At 75-step goals it beats LeWM + CEM at every N, and from N = 30 up it also beats
  LeWM + CEM at N = 300 (p ≤ 0.02). At 50-step goals it helps at small budgets (N = 30 and 50)
  and ties from N = 100; at 25-step goals it loses from N = 50 up. The actor's proposals never
  help at 25 or 50-step goals and lower success when added to critic scoring; more of them is
  worse (at N = 300, N_π = 15 is the best count at every goal distance).

## E14. LeWM + CEM with more replanning or a longer horizon

- **Purpose:** check that the distance-reward agents' win at long goals (E10) comes from the
  critic's value beyond the horizon, not from replanning more often or looking further ahead.
  LeWM + CEM executes all 5 blocks of a plan before replanning, and SAC alone acts every block.
  This was next experiment 1 in `docs/handoff.md`.
- **Configs:** `pusht_baseline_goal50.yaml` and `pusht_baseline_goal75.yaml`, overriding
  `planning.receding_horizon=1` (replan after every block), `planning.horizon=10` or
  `planning.horizon=15` (still executing 5 blocks per plan). Everything else as in E3. Seeds 1–5.
- **Runs:** jobs 312702–312731 (teaching partition, T4; commit f7028d6, run with an uncommitted
  edit to a skill file only), each in its config's folder beside E3's runs. Run on ROSIE account
  `grudzinskio`.
- **Comparison runs:** p is paired by seed against our own rerun of LeWM + CEM on the same test
  episodes (jobs 311294–311303, commit 67e9f05, `2026-12-12_*_job*` in the same folders):
  0.448 ± 0.062 and 0.188 ± 0.051. E3's 0.444 at 50-step goals differs by one episode (GPU
  nondeterminism, see E13). The episode and start-step lists of the two sets of runs were
  checked to be identical.
- **Results (2026-12-13):**

| Variant | Plan blocks H | Blocks executed | 50-step goals | 75-step goals | Planning time per decision |
|---|---|---|---|---|---|
| LeWM + CEM (rerun of E3) | 5 | 5 | 0.448 ± 0.062 | 0.188 ± 0.051 | 1.9 s |
| Replan every block | 5 | 1 | 0.316 ± 0.085 (p = 0.03) | 0.208 ± 0.080 (p = 0.63) | 2.0 s |
| Longer horizon | 10 | 5 | 0.196 ± 0.069 (p = 3e-5) | 0.076 ± 0.041 (p = 0.005) | 4.1 s |
| Longer horizon | 15 | 5 | 0.104 ± 0.098 (p = 3e-4) | 0.068 ± 0.038 (p = 0.001) | 6.3 s |

- **Headline:** neither change closes the gap to critic only (0.480 / 0.436 at 75-step goals,
  E10). Replanning every block ties the baseline at 75-step goals and loses at 50; a horizon of
  10 or 15 blocks loses at both. Plain CEM gets worse the further it looks ahead, so the agents'
  advantage is not what the baseline's 5-block horizon cuts off; it comes from the critic.
  A longer horizon gives CEM 2–3× as many action dimensions to search with the same N = 300 and
  lets the imagined rollout drift further; these runs don't separate the two causes.

## E15. Distance-reward agents: two more training seeds

- **Purpose:** every E10 result rests on one training run per agent. Train each distance-reward
  agent twice more and evaluate every method at 75-step goals, where E10 found the gain. This
  was next experiment 2 in `docs/handoff.md`.
- **Configs:** `configs/train_sac/pusht_reward_distance_gamma09{0,5}.yaml` with `seed=1` or
  `seed=2` (E10's runs are seed 0), unchanged otherwise. Evaluation:
  `pusht_{sac_only,proposals_only,critic_only,guided_cem}_dist09{0,5}_goal75.yaml` with
  `sac.run_directory=<new run>`, `checkpoint_best.pt`, seeds 1–5.
- **Runs** (teaching partition, T4; commit f7028d6, run with an uncommitted edit to a skill file
  only; ROSIE account `grudzinskio`):
  - Frame-latent cache, job 312732 (1 h 04 min, `outputs/jobs/build_latent_cache.py`, not in
    the repo; it calls `data.load_or_encode_frame_latents` as `train_sac.py` does).
  - Training, all four on one node: jobs 312733 and 312754 (γ = 0.9, seeds 1 and 2), 312775 and
    312796 (γ = 0.95, seeds 1 and 2); 4 h 34 min–4 h 42 min each.
    `outputs/train_sac/pusht_reward_distance_gamma09{0,5}/2026-12-13_12-22-05_seed{1,2}`.
  - Evaluation: the 20 jobs after each training job (312734–312753, 312755–312774,
    312776–312795, 312797–312816), in each eval config's folder.
- **Training:** all four ran 3000 iterations without divergence.

| Agent | Training seed | Validation success after iteration 1000 | Best checkpoint |
|---|---|---|---|
| γ = 0.9 | 1 | 0.30–0.60, mean 0.49 | Iteration 1350 (0.60) |
| | 2 | 0.20–0.65, mean 0.42 | Iteration 2050 (0.65) |
| γ = 0.95 | 1 | 0.15–0.55, mean 0.35 | Iteration 1200 (0.55) |
| | 2 | 0.15–0.50, mean 0.29 | Iteration 1350 (0.50) |

- **Results (2026-12-13):** 75-step goals, N = 300, N_π = 15. Training seed 0 repeats E10. p is
  paired by seed against the LeWM + CEM rerun of E14 (0.188 ± 0.051); **bold** marks p ≤ 0.05.
  The last column is the mean over the three training seeds.

| Method | Agent | Training seed 0 (E10) | Seed 1 | Seed 2 | Mean of 3 |
|---|---|---|---|---|---|
| LeWM + SAC | γ = 0.9 | **0.312 ± 0.038** | 0.276 ± 0.092 (p = 0.11) | **0.308 ± 0.072** (p = 0.006) | 0.299 |
| | γ = 0.95 | **0.304 ± 0.077** | 0.200 ± 0.072 (p = 0.63) | 0.208 ± 0.097 (p = 0.70) | 0.237 |
| Proposals only | γ = 0.9 | **0.380 ± 0.104** | **0.308 ± 0.065** (p = 0.01) | **0.332 ± 0.099** (p = 0.01) | 0.340 |
| | γ = 0.95 | **0.312 ± 0.080** | **0.304 ± 0.054** (p = 0.002) | **0.256 ± 0.057** (p = 0.001) | 0.291 |
| Critic only | γ = 0.9 | **0.436 ± 0.097** | **0.328 ± 0.106** (p = 0.03) | **0.396 ± 0.120** (p = 0.02) | 0.387 |
| | γ = 0.95 | **0.480 ± 0.046** | **0.416 ± 0.087** (p = 0.005) | **0.436 ± 0.088** (p = 0.001) | 0.444 |
| SAC-guided CEM | γ = 0.9 | **0.384 ± 0.059** | **0.304 ± 0.085** (p = 0.03) | **0.328 ± 0.072** (p = 0.002) | 0.339 |
| | γ = 0.95 | **0.360 ± 0.056** | **0.328 ± 0.082** (p = 0.01) | **0.332 ± 0.105** (p = 0.03) | 0.340 |

- **Headline:** the gain at 75-step goals holds across training seeds for every CEM-based method:
  all 12 new method × agent × seed results beat LeWM + CEM. Critic only with γ = 0.95 is best in
  every training seed (0.444 over three seeds, 2.4× the baseline). SAC alone does not replicate
  reliably: three of its four new results are no better than the baseline.
- Training seed 0 scored highest in every row, so E10's numbers are optimistic; quote the
  three-seed means. γ = 0.95 is better than 0.9 for critic only in every seed and worse for SAC
  alone and proposals only, but these runs don't test that difference.

## E16. Fewer CEM iterations at 75-step goals

Does critic scoring still help when CEM gets fewer rounds to refine its plans? E13 varied
the population. Here we keep 300 candidates and 30 elites and reduce the usual 30 rounds to
5 or 10. Each plan covers 25 environment steps. Each trial has a 150-step budget.

- **Runs** on 2026-12-14 at commit `b7f97cc` on ROSIE T4s. Jobs 313115–313124 ran 10 rounds,
  313125–313134 ran 5. Each group alternates baseline and critic for seeds 1–5 in order.
  Jobs 313133–313134 used `batch`, the others `teaching`. Run directories follow
  `outputs/eval_planner/<config>/<timestamp>_<job>/`.
- **Reproduce** with `slurm/gpu.sbatch scripts/eval_planner.py` as in the README, using
  `--config-name=pusht_baseline_goal75` and `--config-name=pusht_critic_only_dist095_goal75`
  with `seed=1` through `5`, `cem.num_iterations=5` or `10` and `evaluation.save_videos=false`.
  The critic uses E10's distance reward, γ = 0.95, training seed 0, job 311667, best checkpoint.
- [Analysis notebook](../notebooks/goal75_iterations.ipynb) and [slide](../figures/slides/pusht_goal75_iterations.png).
  All four conditions used the same 50 test episode and start-step pairs within each seed.
  Uncertainty is the 95% t interval across five evaluation seeds. Gains and two-sided tests
  use paired differences. Times are mean seconds per decision, baseline then critic.

| Rounds | Rollouts | Baseline | Critic only | Gain (percentage points) | Paired p | Seconds |
|---|---|---|---|---|---|---|
| 5 | 1,500 | 13.6 ± 7.1% | 25.2 ± 10.9% | +11.6 ± 12.5 | 0.0611 | 0.336 / 0.338 |
| 10 | 3,000 | 18.8 ± 8.2% | 40.0 ± 5.3% | +21.2 ± 9.4 | 0.0033 | 0.659 / 0.683 |

| Rounds | Baseline successes out of 50, seeds 1–5 | Critic successes out of 50, seeds 1–5 |
|---|---|---|
| 5 | 9, 5, 3, 7, 10 | 12, 17, 7, 17, 10 |
| 10 | 14, 10, 5, 10, 8 | 19, 22, 20, 22, 17 |

At 10 rounds the critic won in every seed. Of 250 paired trials, 71 succeeded only with
the critic and 18 only with the baseline. At 5 rounds the interval for the gain includes
zero. This tests the scoring rule as a whole with one checkpoint. E15 replicated the
30-round result across training seeds. Replication at 10 rounds remains open.

## E17. How to spend a fixed rollout budget

E17–E23 ran on 2026-12-14 at `190cdec` (ROSIE account `woodm`, T4s on teaching and batch).
We used `scripts/eval_planner.py`, configs `pusht_baseline` and `pusht_critic_only_dist095`
with the usual goal suffix, and `evaluation.save_videos=false`. The agent is E10's γ = 0.95
distance-reward checkpoint from training seed 0 (job 311667), except where noted.
We varied `cem.num_samples` × `cem.num_iterations` and kept `cem.num_elites` at 10% of
the population. Each plan covers 25 steps. No actor proposals. Logs are in
`slurm_logs/e<number>-<array>_<task>.out`. The first line gives the job ID for
`outputs/eval_planner/<config>/<timestamp>_<job>/` (E19 has a separate root).

**Screen** at 75-step goals, five evaluation seeds (1–5), 50 trials each. Array 313140,
ten tasks per setting in table order, alternating baseline and critic for each seed.
Times are mean T4 seconds per planning decision. Uncertainty is the 95% t interval over seeds.

| Plans × rounds | Rollouts | Baseline (%) | Critic (%) | Seconds, baseline / critic |
|---|---|---|---|---|
| 50 × 30 | 1,500 | 15.6 ± 9.5 | 36.8 ± 9.4 | 0.566 / 0.626 |
| 100 × 15 | 1,500 | 13.6 ± 6.2 | 44.0 ± 8.2 | 0.380 / 0.388 |
| 150 × 10 | 1,500 | 17.2 ± 5.7 | 40.4 ± 11.6 | 0.372 / 0.379 |
| 50 × 10 | 500 | 14.0 ± 5.8 | 36.0 ± 7.5 | 0.195 / 0.213 |
| 50 × 5 | 250 | 14.0 ± 7.2 | 31.6 ± 6.2 | 0.113 / 0.113 |
| 300 × 5 (E16) | 1,500 | 13.6 ± 7.1 | 25.2 ± 10.9 | 0.336 / 0.338 |

At 1,500 rollouts, 100 × 15 had the highest observed critic success. More sequential
rounds cost time even with the same number of rollouts. E18 tests a setting fixed before
reviewing this sweep. E20 and E21 follow up the peak and smallest budget.

## E18. Fresh evaluation seeds and a distance-based choice of planner

Array 313156. At 150 × 10, tasks 0–17 used validation seeds 101–103 and tasks 38–97
used test seeds 6–15. Within each seed we ran baseline then critic at 25, 50 and 75 steps.
Tasks 18–37 paired 300 × 30 baseline with 300 × 5 critic at 75 steps, test seeds 6–15.
Each seed has 50 trials per offset. We checked episode IDs and start steps across methods.
E18–E23 report paired differences by evaluation seed (two-sided t-tests, df = 9).
These are new draws from the same test split. They measure evaluation variation with
fixed checkpoints. Only the 150 × 10 critic vs 300 × 30 baseline at 75 steps was primary.
Other comparisons are exploratory, with unadjusted p-values.

**Primary result.** The 150 × 10 critic reached 46.2% vs 17.4% for the 300 × 30 baseline
(+28.8 ± 2.9 percentage points, p = 3.0e−9). It won on every seed. Among 500 paired trials,
173 succeeded only with the critic and 29 only with the full baseline. Mean time fell
from 1.999 to 0.376 s per decision. With the same 1,500 rollouts, 300 × 5 critic scoring
reached 32.0 ± 5.5% at 0.339 s (+14.2 ± 5.9 points for 150 × 10, p = 0.00041).

The 500 trials at 75 steps cover 498 distinct starts from 353 demonstrations. As a
sensitivity check, resampling whole demonstrations with replacement, retaining their
paired trials (10,000 draws, NumPy seed 42), gives a percentile 95% interval of
+23.5 to +34.1 points for the primary gain.

**Offline selection.** Job 313157 encoded each sampled dataset start and goal using
the frozen encoder. On validation only, try each decile of squared latent distance as
a cutoff, plus both fixed policies. Choose critic scoring above the cutoff and the
baseline otherwise. Maximize pooled successes across the three offsets, breaking ties
toward the larger cutoff. The 30th percentile (303.235864) achieved 264/450 vs 256 for
always critic and 198 for baseline. Freeze the cutoff and look up the selected method's
recorded outcome for each test trial, using no goal offset or trial outcome in the choice.

| Goal | Baseline (%) | Critic (%) | Offline selection (%) | Chose critic (%) |
|---|---|---|---|---|
| 25 | 83.8 ± 4.2 | 59.6 ± 2.9 | 73.0 ± 4.5 | 42.8 |
| 50 | 46.6 ± 3.6 | 52.4 ± 4.3 | 55.4 ± 4.1 | 79.8 |
| 75 | 17.6 ± 3.4 | 46.2 ± 1.6 | 46.6 ± 2.9 | 88.8 |
| Equally weighted | 49.3 ± 1.3 | 52.7 ± 1.6 | 58.3 ± 1.8 | 70.5 |

Across offsets, selection gained 5.6 ± 2.0 points vs always critic (p = 0.00012).
The unit is one seed averaged over its 150 trials. The offline calculation uses
dataset frames and chooses once. E22 evaluates switching on simulator observations.

## E19. Isolate the terminal value

The original baseline and critic score differ in both intermediate rewards and terminal
value. To isolate the latter, run E18's 150 × 10 critic unchanged through the terminal
action draw and Q computation. Pass `torch.zeros_like(terminal_q_values)` in place of
the values to `planning_objective`, retaining all discounted Eq. 11 rewards and the same
random draws. The control still pays for Q computation. Array 313159, seeds 6–15
in order, tasks 0–9 at 75 steps and 10–19 at 25. Diagnostic outputs under
`outputs/overnight/zero_terminal/<config>/<timestamp>_<job>/`.

| Goal | Baseline (%) | Rewards alone (%) | Rewards + critic (%) | Effect of adding terminal Q (points) |
|---|---|---|---|---|
| 25 | 83.8 ± 4.2 | 74.4 ± 3.4 | 59.6 ± 2.9 | −14.8 ± 5.4 (p = 0.00016) |
| 75 | 17.6 ± 3.4 | 12.6 ± 3.3 | 46.2 ± 1.6 | +33.6 ± 3.4 (p = 3.6e−9) |

Terminal value accounts for a large gain on distant goals and hurts on nearby ones.
This comparison cannot identify whether the gain comes from foresight, reduced model
exploitation or both.

## E20. Follow up the highest observed success in E17

Array 313203, 75 steps, 100 × 15, seeds 6–15 in order, alternating `pusht_critic_only_dist090_goal75`
(job 311666) and `pusht_critic_only_dist095_goal75`. The γ = 0.90 checkpoint reached
42.6 ± 3.3% (0.395 s) and γ = 0.95 reached 47.6 ± 4.3% (0.383 s). Neither the
difference between checkpoints (+5.0 ± 5.7 points, p = 0.078) nor the difference between
100 × 15 and 150 × 10 at γ = 0.95 (+1.4 ± 4.5 points, p = 0.50) settles which is better.

## E21. Can 250 rollouts beat 9,000?

Array 313229, 75 steps, 50 × 5, seeds 6–15 in order, alternating baseline and critic.
Critic scoring reached 34.6 ± 4.1% (0.114 s) vs 14.4 ± 4.0% (0.105 s) at the same budget.
Against E18's full baseline (17.4 ± 2.6%, 1.999 s) it won on every seed, gaining
17.2 ± 3.8 points (p = 3.1e−6). It used 1/36 of the rollouts and about 94% less
planning time on T4. These timings exclude training and simulator time.

## E22. Reconsider the scoring rule every 25 steps

**Simulator test.** Array 313363, 30 runs (seeds 6–15, each at 25, 50, 75 steps in order).
Use E18's 150 × 10 critic, ten percent elites, no proposals. Before each replan, measure
squared latent distance from the newest actual observation to the goal. Above E18's
validation cutoff (303.23586425781247), use Eq. 10. Otherwise rank by final distance.
No goal-offset label, remaining time or success flag enters this choice.

The diagnostic always computes Q to preserve the critic planner's random draws.
For nearby goals, zero Q and the first four rewards before `planning_objective`.
The remaining discounted negative distance is a positive multiple of −C, so it
induces the baseline ordering. This preserves the critic planner's sampling stream,
which differs from running the standalone baseline. All ten rounds used the same
choice within each replan. Outputs under `outputs/overnight/adaptive/<config>/<timestamp>_<job>/`.

| Goal | Baseline (%) | Always critic (%) | Switching (%) | Switching minus critic (points) |
|---|---|---|---|---|
| 25 | 83.8 ± 4.2 | 59.6 ± 2.9 | 79.4 ± 3.8 | +19.8 ± 4.6 |
| 50 | 46.6 ± 3.6 | 52.4 ± 4.3 | 67.2 ± 5.7 | +14.8 ± 4.4 |
| 75 | 17.6 ± 3.4 | 46.2 ± 1.6 | 52.0 ± 3.8 | +5.8 ± 4.1 |
| Equally weighted | 49.3 ± 1.3 | 52.7 ± 1.6 | 66.2 ± 2.4 | +13.5 ± 2.1 |

At 0.374 s per decision, switching improved on the fixed critic overall (paired
p = 1.3e−7) but still lost to the baseline at 25 steps by 4.4 ± 3.6 points.
Its mean exceeded the offline selection estimate by 7.9 points. That gap also
includes changes in observation source and random draws. E22 reuses E18 test starts
after inspecting E18, so E23 checks transfer on fresh draws.

## E23. Transfer the cutoff to a different agent

Freeze the E22 cutoff and budget. Use γ = 0.90 (job 311666, the checkpoint in the original
presentation) and evaluation seeds 16–25. Array 313394, nine tasks per seed, goal offsets
25, 50 and 75 in order, each with baseline, `pusht_critic_only_dist090` and switching.
Switching outputs under `outputs/overnight/transfer/<config>/<timestamp>_<job>/`.
This is another draw from the same held-out split with a different checkpoint.
Compare methods within each experiment. E22 vs E23 does not isolate γ.

| Goal | Baseline (%) | Always critic (%) | Switching (%) | Switching minus critic (points) |
|---|---|---|---|---|
| 25 | 80.6 ± 2.5 | 70.2 ± 4.7 | 75.4 ± 4.1 | +5.2 ± 5.4 |
| 50 | 40.0 ± 6.7 | 54.6 ± 4.7 | 61.2 ± 4.5 | +6.6 ± 4.6 |
| 75 | 15.2 ± 2.4 | 45.6 ± 5.8 | 47.8 ± 5.8 | +2.2 ± 3.8 |
| Equally weighted | 45.3 ± 2.6 | 56.8 ± 3.8 | 61.5 ± 3.5 | +4.7 ± 2.6 |

The pooled advantage over always critic replicated (p = 0.0031) at 0.377 s per decision.
Switching beat both fixed methods at 50 steps. The advantage over always critic at 75
was inconclusive (p = 0.23). The baseline still won at 25. These tests use one training
seed per discount. Replication across training seeds is still needed.

### Replaying the scoring diagnostics

The experiments used process-local overrides so the main solver, training objective
and original evaluation defaults stay unchanged. This minimal E22 example runs one
75-step evaluation from the repo root. Use the E23 checkpoint by changing `dist095`
to `dist090`. For E19, replace the three lines starting with `states =` through
`predicted[..., :-1]` and the return with `return predicted, torch.zeros_like(terminal)`.
Keep diagnostic output separate from regular runs because the base config still says
`critic_only`.

```bash
sbatch -J switch75 -p teaching,batch --exclude=dh-node12 -c 8 --gpus=1 -t 00:30:00 -o slurm_logs/%x-%j.out <<'JOB'
#!/bin/bash
set -eu
export MUJOCO_GL=egl OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
.venv/bin/python - --config-name=pusht_critic_only_dist095_goal75 seed=6 \
    cem.num_samples=150 cem.num_elites=15 cem.num_iterations=10 evaluation.save_videos=false \
    +diagnostic.replan_cutoff=303.23586425781247 \
    'hydra.run.dir=outputs/overnight/replay/${hydra:job.config_name}/${now:%Y-%m-%d_%H-%M-%S}_${oc.env:SLURM_JOB_ID,local}' <<'PY'
import runpy
import unittest.mock

import torch

from pgcem.planning import guidance
from pgcem.training import rewards

evaluate = guidance.candidate_rewards_and_terminal_values

def switch(**kwargs):
    predicted, terminal = evaluate(**kwargs)
    states = kwargs["decision_states"]
    far = rewards.latent_distance(latents=states.latent_history[:, -1], goal_latents=states.goal_latents) > 303.23586425781247
    predicted[..., :-1].mul_(far[:, None, None])
    return predicted, terminal * far[:, None]

with unittest.mock.patch.object(guidance, "candidate_rewards_and_terminal_values", switch):
    runpy.run_path("scripts/eval_planner.py", run_name="__main__")
PY
JOB
```

Job 313428 checked this recipe with the same 50 starts as E22 seed 6 at 75 steps.
It got 26/50 vs 25/50 in the original run. Three success flags differed, so matching
starts and random seeds does not imply bitwise replay (see E13). This check is excluded
from all result tables.
