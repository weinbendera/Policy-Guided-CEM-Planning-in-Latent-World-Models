---
paths:
  - "src/**"
  - "scripts/**"
  - "configs/**"
  - "notebooks/**"
  - "slurm/**"
---

# RL research repo structure

How an RL research repo is laid out so it stays open to new agents, environments, trainers and
experiments: where code, configs and results go, and how the package is split.

## Layout

```
src/<package>/
  <concern>/        base/ (its contract) + one package per implementation;
                    modules at the top are shared by every implementation
  <module>.py       shared utilities, as the project needs them
scripts/<script>.py                          thin entry points
configs/<script>/<experiment>.yaml           one complete config per experiment
outputs/<script>/<experiment>/<timestamp>/   one directory per run (gitignored)
notebooks/, figures/                         analysis of finished runs; report figures
slurm/<resource type>.sbatch                 cluster jobs, if the project uses Slurm
```

A concern is anything the research varies. Typical RL concerns are `environments/` (tasks),
`agents/` (each with its own networks and losses) and `training/` (trainer loops); add others
the method needs, such as `planning/` for a model-based planner or `evaluation/`. A concern that
has only one form and never will (a dataset loader, run bookkeeping) is a plain shared module,
not a folder with `base/`.

## Modules

- A concern's `base/` holds its abstract contract, one module per concept (`env.py`, `obs.py`,
  `state.py`), and each implementation package mirrors those modules
  (`environments/<task>/env.py`, ...).
- Code outside an implementation's package depends only on the contract. A planner takes any
  `Agent`, never `SACAgent` or SAC's networks. A shared module never names a specific
  implementation, in code or in docstrings: "a reward for any agent", not "a reward for SAC".
- Modules at a concern's top level are shared by all its implementations. A module only one
  implementation uses lives in that implementation's package: SAC's policy and critic networks
  go in `agents/sac/`, not in a shared `networks/` folder. When a second implementation needs
  one, move it up.
- A contract contains only what callers use. Implementation details (SAC's temperature, its
  target networks) stay inside the implementation.
- Adding an implementation means adding a package, plus a registry entry where configs name it
  (`environment.name: <task>`). If shared code would have to change to fit it, extend the
  contract in `base/` first.
- Import a contract module with a `base_` prefix when an implementation has a module of the
  same name: `from <package>.environments.base import state as base_state`.

## Entry points and configs

- A script in `scripts/` is thin: load the config, seed, make the run directory, build objects
  from the package, run. No method logic lives in a script.
- Each experiment is one OmegaConf YAML file that lists every field with its value. No
  `defaults:` list, no base config to inherit from: one file shows the whole experiment, and
  diffing two configs shows exactly what changed. An ablation or condition is its own file.
- Seeds are the one command-line override (`seed=3`); the run's saved config records it.
- Every hyperparameter lives in the config, never as a literal in code. A value nobody can know
  yet is `???` with a comment saying how to set it, so a run fails rather than guesses.
- Code reads config fields directly (`config.training.save_every`), never `config.get(key,
  default)`: a default in code is a hyperparameter the config doesn't show.
- Seed once, at the entry point. Functions that sample take an `rng: np.random.Generator` or
  `generator: torch.Generator` argument; no global `np.random.*`, `random.*` or
  `torch.manual_seed` calls below the entry point.

## Runs and results

- Each run writes to its own new directory, never into an existing one: the resolved config,
  the git commit (and whether the tree was dirty), metrics, checkpoints, videos.
- Training metrics go to `metrics.csv` (one row per iteration) and TensorBoard, with names
  grouped by prefix: `train/`, `loss/`, `validation/`, `time/`. Evaluation writes
  `metrics.json`. Agents and notebooks read these files; nothing is only printed to a log.
- Validation during training and test-time evaluation share one evaluation path, so a task is
  always judged the same way. What counts as success, and any task-specific metric, belongs to
  the environment's contract (a metrics module beside its state), not to the evaluation code.
- Checkpoints hold everything needed to resume. A resumed run continues in its original
  directory, and its CSV picks up after the checkpoint's iteration.

## Cluster jobs

- One experiment-agnostic batch script per resource type (`slurm/gpu.sbatch`): it runs whatever
  entry point and arguments it is given. Change resources on the command line; add a new type
  only when none fits.
- Never put an account or a personal path in a shared script; each researcher's account comes
  from their environment.

## Notebooks and figures

- Notebooks analyse finished runs: they read run directories and plot. They never train, and
  never hold code a script needs. Anything used by two notebooks moves into the package.
- Load runs by path from the run directory and its saved config, not by retyping
  hyperparameters, so a chart always shows what was actually run.
- Every figure the report uses is saved from code to a file (`figures/<name>.pdf`), with axis
  labels and units, so it can be regenerated. Notebooks are committed without outputs.
