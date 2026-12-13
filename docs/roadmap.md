# Roadmap

The order to implement the stubs in `src/pgcem/`, `scripts/` and `notebooks/`. Every stub raises
`NotImplementedError` and its docstring is its spec, citing `docs/algorithms.md`. Each step ends
with a check that must pass before the next one starts.

Ground rules:
- The method's design questions are decided: see "Decisions" in `docs/algorithms.md`. A new
  question is the user's call: add it under "Open questions" there, put its evidence in
  `docs/handoff.md`, ask, and never pick a value silently. A `???` left in `configs/` says in its comment how to set it.
- Keep `ruff` clean, follow `.agents/rules/research-coding-style.md`, and commit each step on a
  branch.
- Pytest is not a dependency yet. If a step needs unit tests (the equations are good
  candidates), ask before adding it.

## 0. Set up on ROSIE

Once per clone, from the repository root in your ROSIE home directory:

1. `uv sync --frozen`, `bash .agents/scripts/link-agent-tools.sh`, `uv run nbstripout --install`.
2. Set the Slurm account and `STABLEWM_HOME` in `~/.bashrc` (the `rosie-scheduling` skill and
   README "Setup"), and download the Push-T dataset (README).
3. Check a GPU node sees the environment:
   `srun -p teaching -c 2 --gpus=1 -t 5 .venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"`.
4. Reproduce upstream's baseline as the reference number:
   `sbatch -J lewm_baseline slurm/gpu.sbatch lewm/eval.py --config-name=pusht policy=quentinll/lewm-pusht`.

**Done when** the upstream run finishes and its success rate is recorded (it appends to
`$STABLEWM_HOME/quentinll/pusht_results.txt`). LeWM reports 96.0 ± 2.83% (LeWM Table 5).

## 1. Baseline through our own code

Implement `runs`, `data.load_dataset`, `data.fit_normalizers` and `data.split_episodes`,
`world_model.load_frozen_world_model`, `environments/` (registry, `pusht/env.py`,
`state.py`, `obs.py`, `metrics.py`), `planning/cem.py`, the baseline path of `planning/solver.py`,
`evaluation/evaluate.py` and `scripts/eval_planner.py`. Also measure the action scale c, the
largest |z-scored action| in the dataset, and set `policy.action_scale` in
`configs/train_sac/pusht.yaml`.

**Done when** `configs/eval_planner/pusht_baseline_upstream.yaml` evaluates the same 50
episodes as step 0 and matches its success rate; `pusht_baseline.yaml` runs on the test
split; and each run directory holds the resolved config, `metadata.json`, `metrics.json` and
videos.

## 2. Latents, decision states and rewards

Implement the rest of `world_model.py`, `environments/pusht/decision_state.py`,
`data.load_pixels` and `training/rewards.py`.

**Done when** `rollout_latents` matches `LeWM.rollout` on the same inputs, and along expert
trajectories the reward toward a later frame of the same episode is mostly positive.

## 3. SAC in imagination

Implement `agents/sac/` (`agent.py`, `gaussian_policy.py`, `twin_critic.py`, `losses.py`),
`training/replay_buffer.py`, `training/imagination.py`, `training/sac/trainer.py`,
`data.sample_start_and_goal_rows` and `scripts/train_sac.py`. The loop, `metrics.csv`, TensorBoard and checkpoints already work in
`training/base/`; the trainer only fills its hooks.
Size `num_start_states`, `updates_per_iteration` and `num_iterations` in
`configs/train_sac/pusht.yaml` with a short run, and fill their `???`.

**Done when** a short ROSIE run's `metrics.csv` shows a stable `loss/critic`, a rising
`train/mean_reward` and entropy near its target, and a run killed mid-way resumes from its
checkpoint with its CSV continuing where it stopped.

## 4. SAC alone and guided planning

Implement `planning/guidance.py`, the guided paths of `planning/solver.py` and the `sac_only`
path of `scripts/eval_planner.py`. Then set `sac.run_directory` in the non-baseline eval
configs (all goal distances) to the trained run.

**Done when** the five 25-step configs (`pusht_<method>.yaml`) run end to end for one seed.

## 5. Results

On the test split, run 5 seeds × 5 methods, plus sweeps of `cem.num_samples` and `cem.num_policy_samples`
(15, 30, 75) for the compute plot. Implement
`evaluation/statistics.py` and `evaluation/plotting.py`, and run `notebooks/results.ipynb`.
Every method runs at all three goal distances: `pusht_<method>.yaml` (25 steps),
`pusht_<method>_goal50.yaml` and `pusht_<method>_goal75.yaml`.

**Done when** the notebook reproduces every table and figure from `outputs/`, and the figures
are saved in `figures/`.
