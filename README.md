# Policy-Guided CEM Planning in Latent World Models

CSC 5661 final project, by Alec Weinbender, Michael Wood and Oliver Grudzinski.

LeWorldModel (LeWM) plans with the Cross-Entropy Method (CEM). CEM samples action
sequences blindly and scores each one only by the latent L2 distance between its
final predicted state and the goal. That makes planning expensive, with thousands
of imagined rollouts per decision. It is also greedy: the score ignores anything
beyond the 25-step horizon, so plans that need a detour lose out.

We train a goal-conditioned Soft Actor-Critic (SAC) agent entirely inside a frozen,
pretrained LeWM. Training uses Push-T with start states from the offline dataset
and hindsight goals taken from later frames of the same trajectory. We tested
latent progress, $r_t = d(z_t, z_g) - d(z_{t+1}, z_g)$, and a penalty for remaining
distance, $r_t = -d(z_{t+1}, z_g)/270$. The agent guides LeWM's CEM planner in two ways:

1. **Policy proposals.** Part of each CEM population is sampled from the SAC policy
   instead of a blind Gaussian.
2. **Critic scoring.** Plans are scored by predicted reward plus a discounted
   twin-critic value at the horizon, instead of terminal L2 distance:

$$J = \sum_{k=0}^{H-1} \gamma^k r_{t+k} + \gamma^H \min(Q_1, Q_2)(\hat z_{t+H}, a_{t+H}, z_g)$$

We compare LeWM + CEM (the baseline), LeWM + SAC alone and LeWM + SAC-guided CEM.
Ablations use proposals only and critic scoring only. The main metric is success
rate on held-out goals, reported as mean ± 95% CI over 5 evaluation seeds.

At 75-step goals, critic scoring alone with the distance reward and γ = 0.95
reached **44.4%** success across three training seeds, compared with **18.8%**
for LeWM + CEM. At 25-step goals the baseline won. See [E10 and E15](docs/experiments.md)
for the per-seed results and [the diagnosis](docs/handoff.md) for why the reward matters.

## Repository layout

```
lewm/                 Code from the LeWM paper's repository, unmodified (MIT)
  jepa.py             LeWM model: encode, predict, rollout, and the CEM cost
  module.py           Predictor transformer, action encoder, projector MLPs, SIGReg loss
  eval.py             MPC evaluation: plan with CEM, act, replan, report success rate
  config/eval/        Hydra configs: pusht (our main task), tworoom, cube, reacher
  config/eval/solver/cem.yaml   CEM hyperparameters
  LICENSE
docs/
  algorithms.md       The method: numbered equations, pseudocode, open questions
  handoff.md          Status, results, what's wrong and what to try next: start here
  notation.md         Every symbol, what it means and its name in code
  experiments.md      Every experiment's settings, runs and headline results
src/pgcem/            Our library code: SAC agent, guided planner, plotting helpers
scripts/              Entry points, one per kind of job (train_sac.py, eval_planner.py,
                      diagnose_planners.py)
configs/              One complete config per experiment: configs/<script>/<experiment>.yaml
notebooks/            Analysis of finished runs (committed without outputs)
figures/              Figures for the report, saved from code
AGENTS.md             Instructions for coding agents (Claude Code, Codex, Cursor, ...)
.agents/              Agent tooling (skills, rules, ontology); the only committed copy
slurm/gpu.sbatch      Runs any entry point on one ROSIE GPU
pyproject.toml        Dependencies, with the reason for each version pin; ruff config
uv.lock               Exact locked versions (commit it)
```

Our own code lives in `src/pgcem/`, not in `lewm/`, so `lewm/` stays a clean copy of
upstream. Experiments follow one pattern:

```
scripts/<script>.py                         Entry point, e.g. train_sac.py
configs/<script>/<experiment>.yaml          One complete config per experiment
outputs/<script>/<experiment>/<timestamp>/  One directory per run (gitignored)
notebooks/<topic>.ipynb                     Reads runs from outputs/ and plots them
```

On ROSIE, set your Slurm account once in `~/.bashrc` (`export SBATCH_ACCOUNT=<account>` and
`export SLURM_ACCOUNT=<account>`; `sacctmgr -nP show assoc user=$USER format=account` lists
yours), then submit from the repository root:

```bash
sbatch -J pusht slurm/gpu.sbatch scripts/train_sac.py --config-name=pusht seed=3
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/). From the repository root, run:

```bash
uv sync
```

This creates `.venv/` with Python 3.12 and installs the exact versions in `uv.lock`.

- **Linux (ROSIE):** PyTorch comes from the CUDA 12.6 index.
- **Windows:** you get the CPU-only build, which is enough for writing and
  debugging code.

**Coding agents.** Agent tooling (skills, rules) is committed only in `.agents/`. Each
tool's own folder (`.claude/`, `.cursor/`, `.mcp.json`, ...) is made of local links into
it and is gitignored. Make the links after cloning, and again after pulling new skills
or rules:

```bash
bash .agents/scripts/link-agent-tools.sh
```

On Windows, turn on Developer Mode first (Settings → System → For developers) and run
it from Git Bash: creating symlinks needs Developer Mode, and the script stops with a
message without it. Linux and macOS need nothing extra.

**Notebooks.** Notebooks are committed without their outputs, so diffs stay small and
teammates don't conflict over charts. Turn on the Git filter that strips them, once
per clone (your own copy keeps its outputs):

```bash
uv run nbstripout --install
```

Open notebooks with the project's `.venv` as the kernel. Save any figure the report
needs to `figures/` from code, so it can be regenerated.

`eval.py` needs an NVIDIA GPU, so run evaluation and training on ROSIE. Install
uv there once with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

Run commands with `uv run`, as in the examples below, or activate `.venv` first.
Add dependencies with `uv add <package>` so `pyproject.toml` and `uv.lock` stay in
sync.

stable-worldmodel keeps datasets, checkpoints and results under `$STABLEWM_HOME`
(default `~/.stable_worldmodel`). Point it at a disk with room for the data:

```bash
export STABLEWM_HOME=/path/to/storage        # PowerShell: $env:STABLEWM_HOME = "D:\stablewm"
```

**Push-T dataset** (about 13 GB compressed). This is a single zstd-compressed HDF5
file, so decompress it with `zstd`, not `tar`. It must end up at
`$STABLEWM_HOME/datasets/pusht_expert_train.h5`:

```bash
uv run hf download quentinll/lewm-pusht pusht_expert_train.h5.zst \
  --repo-type dataset --local-dir "$STABLEWM_HOME/datasets"
zstd -d --rm "$STABLEWM_HOME/datasets/pusht_expert_train.h5.zst"
```

**Pretrained LeWM checkpoint.** No manual step is needed. Passing
`policy=quentinll/lewm-pusht` downloads `config.json` and `weights.pt` from
[Hugging Face](https://huggingface.co/quentinll/lewm-pusht) into
`$STABLEWM_HOME/checkpoints/` on first use. Checkpoints for the other environments
are listed in the [LeWM collection](https://huggingface.co/collections/quentinll/lewm).

## Running the LeWM + CEM baseline on Push-T

Run this from the repository root:

```bash
uv run python lewm/eval.py --config-name=pusht policy=quentinll/lewm-pusht
```

Metrics are printed and appended, along with the full config, to
`$STABLEWM_HOME/quentinll/pusht_results.txt`. A video for each episode is saved
to the same folder. Any config value can be overridden on the command line. For
example, the compute-vs-success comparison varies the CEM population:

```bash
uv run python lewm/eval.py --config-name=pusht policy=quentinll/lewm-pusht solver.num_samples=100 seed=1
```

## Running our experiments

Our code reproduces that baseline exactly: `pusht_baseline_upstream.yaml` draws the
same 50 episodes as `lewm/eval.py` and matches it episode for episode (96%). Every
run writes its config, `metadata.json`, `metrics.json` (with per-episode results) and
videos to `outputs/<script>/<experiment>/<timestamp>_<Slurm job id>/`.

**Trained agents are in the repo.** The evaluations load these four checkpoints, committed
at the paths the configs name (11.7 MB each; the training config is stored inside, so the
file alone rebuilds the agent). After setup, skip steps 1 and 2 to evaluate or diagnose
these agents. The raw evaluation and training logs for the notebook are not in the clone.

| Agent | `checkpoint_best.pt` under `outputs/train_sac/` | Best iteration | Configs |
|---|---|---|---|
| c = max, progress reward (Eq. 3) | `pusht/2026-12-04_01-41-10_307352/` | 1 | `pusht_<method>*.yaml` |
| c = q99, progress reward | `pusht_action_scale_q99/2026-12-04_02-03-38_307468/` | 2550 | `*_q99*.yaml` |
| c = q99, distance reward (Eq. 11), γ = 0.9 | `pusht_reward_distance_gamma090/2026-12-12_22-10-07_311666/` | 1900 | `*_dist090*.yaml` |
| c = q99, distance reward, γ = 0.95 | `pusht_reward_distance_gamma095/2026-12-12_22-10-07_311667/` | 2200 | `*_dist095*.yaml` |

1. **Train SAC.** The first run encodes every dataset frame once into
   `$STABLEWM_HOME/latents/` (about an hour, ~1.8 GB), because random frame reads
   are slow; later runs load that file.
   ```bash
   sbatch -J sac_pusht -c 16 slurm/gpu.sbatch scripts/train_sac.py --config-name=pusht
   ```
2. **Point the evaluations at the agent.** Set `sac.run_directory` in the
   non-baseline `configs/eval_planner/` files to that run's directory.
3. **Evaluate** each method, goal distance and seed (1–5):
   ```bash
   sbatch -J pusht_guided_cem_s1 slurm/gpu.sbatch scripts/eval_planner.py --config-name=pusht_guided_cem seed=1
   ```
   The compute study overrides `cem.num_samples` (75, 150) or
   `cem.num_policy_samples` (30, 75) on the command line.
4. **Plot.** Run `notebooks/results.ipynb`; it reads `outputs/` and saves the report
   figures to `figures/`.
5. **Diagnose** (optional, not a reported result): where the planners' plans go wrong,
   judged against the real simulator, one config per goal distance. It writes
   `plans.npz`, `summary.json` and `report.txt`; the findings are in `docs/handoff.md`.
   ```bash
   sbatch -J diagnose_goal25 -c 16 slurm/gpu.sbatch scripts/diagnose_planners.py --config-name=pusht_goal25
   ```

## How LeWM plans

These are the facts about LeWM's planner that the SAC agent and guided planner
have to match.

- **Latent state.** A 192-d vector: the CLS token of a ViT-tiny encoder (patch
  size 14, 224×224 input) passed through a projector MLP.
- **Actions come in blocks.** With a frameskip of 5, each planning step is five
  2-D Push-T actions concatenated into one 10-d vector. A horizon of 5 blocks
  therefore covers 25 environment steps.
- **Actions are z-scored.** `eval.py` fits a `StandardScaler` to the dataset's
  actions. CEM searches in that normalized space, and stable-worldmodel's
  `WorldModelPolicy` un-normalizes the plan before stepping the environment. The
  SAC policy must output actions in the same space. A plain `tanh` output only
  reaches ±1 standard deviation unless it is rescaled.
- **Baseline cost.** `JEPA.criterion` in [lewm/jepa.py](lewm/jepa.py) computes the
  squared L2 distance between the last predicted embedding and the goal
  embedding. This is the cost $C$ that critic scoring replaces.
- **CEM budget.** Each replan runs 30 iterations of 300 candidates (keeping the
  top 30, with initial σ = 1), so 9,000 imagined rollouts. The plan's first 5
  blocks (25 env steps) are executed before replanning.
- **Evaluation protocol.** `eval.py` draws 50 start states (seed 42) from
  `pusht_expert_train`. Each goal is the state 25 steps later in the same
  episode, and the agent gets a budget of 50 environment steps.
- **Where the planner changes go.** The candidate sampling and the cost call both
  live in `stable_worldmodel/solver/cem.py` (`CEMSolver.solve`). Policy proposals
  replace part of the Gaussian sample there. Critic scoring replaces the
  model's `get_cost`.
- **Which class actually loads.** The Hugging Face checkpoint is instantiated as
  `stable_worldmodel.wm.lewm.LeWM`, stable-worldmodel's port of
  [lewm/jepa.py](lewm/jepa.py) with the same layers and parameter names. Read
  `jepa.py` to understand the model, but the object you get at runtime comes from
  stable-worldmodel.

## Where `lewm/` comes from

The files in `lewm/` are byte-for-byte copies of
[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) at commit
[`8edfeb3`](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac)
(22 May 2026). They are © 2026 Lucas Maes under the MIT License; see
[lewm/LICENSE](lewm/LICENSE). Please don't edit them in place. Put changes in our
own modules so upstream updates stay easy to diff.

Left out, because we use the frozen pretrained model and don't retrain it:

- `train.py`, `utils.py` and `config/train/`, which train LeWM
- `config/eval/solver/adam.yaml`, a gradient-based planner we don't compare against
- the demo GIF and upstream README

**Version pins** (also explained in `pyproject.toml`):

- **stable-worldmodel is pinned to 0.1.1**, the latest release. Its unreleased
  `main` branch reorganizes planning: solvers move to `stable_worldmodel.planning`
  and take a `cost=` evaluator with pluggable objectives. That change breaks
  `lewm/eval.py`. When the next release ships, it may be worth moving to it, since
  pluggable objectives fit this project well.
- **transformers is capped below 5.9.** Version 5.9.0 renamed the ViT layers, and
  the pretrained LeWM checkpoints store their encoder weights under the old names,
  so they fail to load with newer versions.

## References

- L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero. *LeWorldModel: Stable
  End-to-End Joint-Embedding Predictive Architecture from Pixels.* 2026.
  [arXiv:2603.19312](https://arxiv.org/abs/2603.19312) ·
  [code](https://github.com/lucas-maes/le-wm) · [website](https://le-wm.github.io/)
- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum
  Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML 2018.
  [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- N. Hansen, H. Su, X. Wang. *TD-MPC2: Scalable, Robust World Models for Continuous
  Control.* ICLR 2024. [arXiv:2310.16828](https://arxiv.org/abs/2310.16828)
- [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), which
  provides the environments, datasets, planners and evaluation harness.

```bibtex
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint},
  year={2026}
}
```
