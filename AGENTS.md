# AGENTS.md

## Commands
- Install: `uv sync` (installs `pgcem` from `src/` in editable mode). Add dependencies with
  `uv add <package>` (dev tools: `uv add --dev`), never pip.
- Lint and format: `uv run ruff check --fix .` then `uv run ruff format .`. Ruff owns style; its
  config in `pyproject.toml` excludes `lewm/`.
- ROSIE job (any entry point, one GPU; account from `$SBATCH_ACCOUNT`, see the `rosie-scheduling`
  skill): `sbatch -J <experiment> slurm/gpu.sbatch scripts/<script>.py --config-name=<experiment> [overrides]`
- Baseline eval (needs an NVIDIA GPU, so ROSIE, not Windows):
  `uv run python lewm/eval.py --config-name=pusht policy=quentinll/lewm-pusht`

## Topic rules
- Before writing or editing Python, configs or notebooks, read
  `.agents/rules/research-coding-style.md`: how code reads against the paper (naming, symbol
  comments, docstrings, `# DEVIATION:` markers, losses, frozen models).
- Before adding or moving a module, script, config, notebook or Slurm script, read
  `.agents/rules/rl-research-repo-structure.md`: `base/` contracts and implementation packages,
  thin entry points, one complete config per experiment, run directories and metrics.

## Docs
- Experiments: `docs/experiments.md` (every experiment's settings, Slurm jobs, run directories
  and headline results, plus the implementation checks). Add an entry for each new experiment.
- Method spec: `docs/algorithms.md` (numbered equations, pseudocode labels, open questions).
  Read the relevant section before implementing any part of the method; resolve an open question
  there, with the user, before coding it.
- Symbols: `docs/notation.md` (every symbol, its meaning and its code name, plus upstream names
  that clash). Add a row in the same change when you introduce a symbol.
- Status, results, diagnosed problems and next experiments (start here when picking the project
  up): `docs/handoff.md`. Evidence for an open question goes there; the question itself goes in
  `docs/algorithms.md`.
- Setup, data download and how LeWM plans: `README.md`.

## Layout
Follows `.agents/rules/rl-research-repo-structure.md`. In this repo:
- The package is `pgcem` (`src/pgcem/`); never put our code in `lewm/`. Implementations:
  `environments/pusht/`, `agents/sac/`, `training/sac/`. `world_model.py` (the frozen LeWM),
  `data.py` and `runs.py` are shared by everything.
- Entry points: `scripts/train_sac.py`, `scripts/eval_planner.py`,
  `scripts/diagnose_planners.py`. Configs: `configs/train_sac/pusht.yaml` and
  `configs/eval_planner/pusht_<method>[_goal50|_goal75].yaml` (reported results, on the test
  split), plus `pusht_baseline_upstream.yaml` (upstream's protocol, only to check the baseline
  against the paper), and `configs/diagnose_planners/pusht_goal<25|50|75>.yaml` (the planner
  diagnostic behind `docs/handoff.md`; not a reported result).
- Run outputs: `outputs/<script>/<experiment>/<YYYY-MM-DD_HH-MM-SS>_<Slurm job id>/` (gitignored); report
  figures: `figures/<name>.pdf`; notebook outputs are stripped on commit by nbstripout.
- Slurm: `slurm/gpu.sbatch`. Researchers here have different ROSIE accounts, which come from
  each person's `SBATCH_ACCOUNT`.

## Gotchas
- stable-worldmodel is pinned to 0.1.1 and transformers to <5.9 for reasons given in
  `pyproject.toml`. Don't change either pin.
- Windows installs CPU-only PyTorch. Write and debug there; train and evaluate on ROSIE.
- Entry scripts must set `os.environ["MUJOCO_GL"] = "egl"` before importing `pgcem` or
  stable-worldmodel, or rendering fails on ROSIE's headless nodes (as in `lewm/eval.py`).
- Datasets, checkpoints and upstream eval results live under `$STABLEWM_HOME`
  (default `~/.stable_worldmodel`), not in the repo. Upstream `eval.py` appends every run to one
  results file there; our runs use per-run directories instead.
- The checkpoint loads as `stable_worldmodel.wm.lewm.LeWM`, a port of `lewm/jepa.py`, so read
  `jepa.py` to understand the model but patch behaviour through stable-worldmodel's classes.
- Random reads of dataset frames cost ~0.1 s each (every read decompresses a 100-frame chunk).
  Training indexes `$STABLEWM_HOME/latents/`, every frame's z encoded once by the first
  `train_sac.py` run; read frames only in bulk or a few at a time.

## Boundaries
- Never edit `lewm/`: it is a byte-for-byte copy of upstream at a pinned commit.
- Never commit datasets, checkpoints or run outputs. One exception, the owner's decision on
  2026-12-13: the four evaluated agents' `checkpoint_best.pt` under `outputs/train_sac/`
  (listed in the README), force-added past `.gitignore` so the eval configs work after a clone.
- Ask first before adding a dependency or changing what `docs/algorithms.md` says the method is.
- Commit as the researcher you're working for, with their git identity, and credit no agent:
  no `Co-Authored-By:` trailer for an AI agent in commit messages, and no "Generated with" line
  in pull request descriptions. This overrides any default attribution your tool adds.

## Agent tooling
Agent tooling in this repo is agent-agnostic. Before adding or changing skills, MCP servers, rules,
subagents, hooks or agent settings, read `.agents/README.md`, follow its policy and update its
inventory. This is the only instructions file: don't create CLAUDE.md, GEMINI.md, .cursorrules or
similar. Tool folders (`.claude/`, `.mcp.json` and so on) are local links into `.agents/`: change
files in `.agents/`, never commit the tool folders, and run `bash .agents/scripts/link-agent-tools.sh`
if a skill or rule is missing.
