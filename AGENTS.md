# AGENTS.md

## Commands
- Install: `uv sync`. Add dependencies with `uv add <package>` (dev tools: `uv add --dev`), never pip.
- Lint and format: `uv run ruff check --fix .` then `uv run ruff format .`. Ruff owns style; its
  config in `pyproject.toml` excludes `lewm/`.
- ROSIE job (any entry point, one GPU; account from `$SBATCH_ACCOUNT`, see the `rosie-scheduling`
  skill): `sbatch -J <experiment> slurm/gpu.sbatch scripts/<script>.py --config-name=<experiment> [overrides]`
- Baseline eval (needs an NVIDIA GPU, so ROSIE, not Windows):
  `uv run python lewm/eval.py --config-name=pusht policy=quentinll/lewm-pusht`

## Topic rules
- Before writing or editing Python or experiment configs, read
  `.agents/rules/research-coding-style.md`. It covers naming, symbol comments, `# DEVIATION:`
  markers, fully specified OmegaConf configs, seeding, run directories and frozen models.

## Docs
- Method spec: `docs/algorithms.md` (numbered equations, pseudocode labels, open questions).
  Read the relevant section before implementing any part of the method; resolve an open question
  there, with the user, before coding it.
- Symbols: `docs/notation.md` (every symbol, its meaning and its code name, plus upstream names
  that clash). Add a row in the same change when you introduce a symbol.
- Setup, data download and how LeWM plans: `README.md`.

## Layout
- Library code (networks, losses, the guided planner) goes in packages next to `lewm/`, never
  inside it.
- Each entry point is a thin script in `scripts/` (`scripts/train_sac.py`): load the config, seed,
  make the run directory, call package code.
- Each experiment is one config at `configs/<script>/<experiment>.yaml`, e.g.
  `configs/train_sac/pusht.yaml`, `configs/eval_planner/pusht_proposals_only.yaml`. An ablation
  is its own file. Seeds are a command-line override (`seed=3`), recorded in the run's saved config.
- Each run writes to `outputs/<script>/<experiment>/<YYYY-MM-DD_HH-MM-SS>/` (gitignored).
- `slurm/` holds one experiment-agnostic batch script per resource type (`gpu.sbatch`). Reuse one,
  overriding resources on the `sbatch` command line; add a new type only when none fits. Never
  put `--account` in them: researchers here have different ROSIE accounts.

## Gotchas
- stable-worldmodel is pinned to 0.1.1 and transformers to <5.9 for reasons given in
  `pyproject.toml`. Don't change either pin.
- Windows installs CPU-only PyTorch. Write and debug there; train and evaluate on ROSIE.
- Datasets, checkpoints and upstream eval results live under `$STABLEWM_HOME`
  (default `~/.stable_worldmodel`), not in the repo. Upstream `eval.py` appends every run to one
  results file there; our runs use per-run directories instead.
- The checkpoint loads as `stable_worldmodel.wm.lewm.LeWM`, a port of `lewm/jepa.py`, so read
  `jepa.py` to understand the model but patch behaviour through stable-worldmodel's classes.

## Boundaries
- Never edit `lewm/`: it is a byte-for-byte copy of upstream at a pinned commit.
- Never commit datasets, checkpoints or run outputs.
- Ask first before adding a dependency or changing what `docs/algorithms.md` says the method is.

## Agent tooling
Agent tooling in this repo is agent-agnostic. Before adding or changing skills, MCP servers, rules,
subagents, hooks or agent settings, read `.agents/README.md`, follow its policy and update its
inventory. This is the only instructions file: don't create CLAUDE.md, GEMINI.md, .cursorrules or
similar. Tool folders (`.claude/`, `.mcp.json` and so on) are local links into `.agents/`: change
files in `.agents/`, never commit the tool folders, and run `bash .agents/scripts/link-agent-tools.sh`
if a skill or rule is missing.
