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
- Success rates are means over 5 seeds (1–5) ± the 95% confidence half-width (Student's t, 4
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
- **Results:** pending.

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
- **Results:** pending.

## E11. Low-compute CEM

- **Purpose:** test where policy proposals should help most, with too few samples or
  iterations for CEM alone. E6 swept only the c = max agent.
- **Configs:** the 25-step configs with `cem.num_samples` = 75 or 150 (I = 30), or
  `cem.num_iterations` = 5 or 10 (N = 300). Seeds 1–5.
- **Runs:**
  - The baseline: I only, since E3 has N.
  - The q99 agent's proposals only and guided CEM: jobs 311728–311777.
  - Both distance-reward agents: within 311778–311977, after their training.
- **Results:** pending.
