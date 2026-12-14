---
name: rosie-scheduling
description: Running jobs on ROSIE, MSOE's Slurm cluster, for any user and any project - hardware and partitions, Slurm accounts by role and their limits, how ROSIE counts CPUs, Python environments with uv, writing and submitting sbatch scripts, chaining and resuming jobs, and monitoring. Use when submitting, sizing or debugging a job on ROSIE, choosing a partition or account, or setting up a project's environment there.
---

# ROSIE scheduling

ROSIE is MSOE's Slurm cluster. You log in to `dh-mgmt3`, a management node: edit, submit and
monitor there, but never train or benchmark on it. Every run goes through `sbatch` (batch) or
`srun` (interactive) onto a compute node. Light work that only reads results (`ruff`, `--help`,
looking at logs) is fine on the login node.

Facts below were checked in October–November 2026. Cluster settings change; re-check with the
commands given when something doesn't match.

## First: find the user's account

Which account a job runs under sets its time limit and how many jobs run at once, so settle this
before writing any script. List the user's accounts and their QOS limits:

```bash
sacctmgr -nP show assoc user=$USER format=account,qos,defaultqos   # accounts you can use
sacctmgr -nP show user $USER format=defaultaccount                 # the one used if you pass none
sacctmgr -nP show qos format=name,maxwall,maxjobspu                # each QOS's limits
```

Known accounts:

| Account | Who has it | QOS | Time per job | Running jobs |
|---|---|---|---|---|
| `students` | Students, for coursework; the default account | `interactive` | 24 hours | 4 per user |
| `undergrad_research` | Students granted undergraduate-research access | `normal` | The partition's max (7 days on `teaching`, 2 on `batch`, 21 on `dgx`) | No cap |

Other accounts (faculty, staff, research groups) exist but aren't recorded here. Use what
`sacctmgr` reports, and add a row to this table when you learn one.

- If the user has more than one account, ask which one this project should use, unless the
  project's agent instructions already say. Coursework usually belongs on `students`.
- Set the account in the user's environment, not in shared scripts, so one script serves
  researchers with different accounts. Add to `~/.bashrc` on ROSIE:
  ```bash
  export SBATCH_ACCOUNT=<account>   # read by sbatch
  export SLURM_ACCOUNT=<account>    # read by srun
  ```
  Check it with `echo $SBATCH_ACCOUNT` before submitting. Without it, jobs use the default
  account, and on `students` the fifth job waits on `QOSMaxJobsPerUserLimit`. `-A <account>` on
  the command line overrides it for one job.
- Check that the account can use a partition before targeting it:
  `scontrol show partition <name> | grep -E "Allow(Accounts|Qos)"`.
- A pending job can be moved to another account, time limit included (works as a regular user):
  `scontrol update jobid=<id> account=<account> qos=<qos> timelimit=3-00:00:00`.

## Hardware

| Partition | Nodes | Per node | GPUs per node | Max time |
|---|---|---|---|---|
| `teaching` (default) | `dh-node[1-20]` | 36 cores / 72 threads, 358 GB | 4 × Tesla T4 (15 GB) | 7 days |
| `batch` | `dh-node[1-20]` | same | same | 2 days |
| `desktop` | `dh-node[1-20]` | same | same | 7 days |
| `highmem` | `dh-node[19-20]` | 36 cores / 72 threads, 717 GB | 4 × T4 | 7 days |
| `dgx` | `dh-dgx1-[1-3]` | 40 cores / 80 threads, 478 GB | 8 × V100 | 21 days |
| `dgxh100` | `dh-dgxh100-[1-2]` | 112 cores / 224 threads, 1.9 TB | 8 × H100 | 21 days |

`teaching`, `batch` and `desktop` are the same 20 nodes. A job's time limit is the smaller of the
partition's max and the account's QOS limit. Live state: `sinfo -N -o "%N %c %G %t"`.
`teaching` is often busy; `sbatch --test-only <script>` prints when a job would start without
submitting it.

Which GPUs to use (local advice from ROSIE users, December 2026):

- `dgx` (V100) is the usual choice for research compute; `teaching` (T4) for light work.
- `dgxh100` (H100) is rarely free. Never hold it for more than one day; use `dgx` for long runs.
- `--test-only` estimates can be far too pessimistic when a large job array is queued (it said
  three weeks for a `dgx` job that `srun` started at once). To take whichever frees up first,
  list several partitions: `sbatch -p dgx,teaching ...` runs on the first that can start it.
- Long-running `tmux` sessions on `dh-mgmt3` can get you removed from it. Batch jobs don't need
  `tmux`; keep the login node for editing, submitting and monitoring.

## How Slurm counts CPUs here

ROSIE uses `CR_CORE_MEMORY,CR_ONE_TASK_PER_CORE`: Slurm hands out whole physical cores, and
`--cpus-per-task` counts hyperthreads. `--cpus-per-task=32` is **16 physical cores**, two
hyperthreads each, and the job is confined to them (cgroups). `--exclusive` gives the whole node.

So for N single-threaded worker processes (data loaders, rollout workers, actors), ask for
`--cpus-per-task=2N` if each needs its own core. One measurement of a CPU-bound PyTorch workload
on a `teaching` node: near-linear speed-up up to 16 processes, about 25× at 36 (one per core),
and only about 20% more from filling the hyperthreads (64–70 processes).

Set `OMP_NUM_THREADS` (and call `torch.set_num_threads`) to match the CPUs you asked for;
otherwise libraries may start more threads than the job was given, and they fight over its cores.

## Python environment with uv

Keep the project in your home directory (`/home/ad.msoe.edu/<user>`, NFS-shared with every
compute node) and build its `.venv` there once, from the login node:

```bash
cd ~/<path to project>
uv sync --frozen
```

- The venv's interpreter (e.g. `/usr/local/miniforge/miniforge3/bin/python3.12`) exists on the
  compute nodes too, so one `.venv` works everywhere.
- Queued and running jobs read the same `.venv`. A plain `uv sync` removes every package outside
  the extras and groups you name, which can break them. If the project has optional extras, use
  `uv sync --frozen --inexact --all-extras`, and check first with `--dry-run`.
- Linux PyTorch wheels built for CUDA 12.x run on the T4s (checked with cu128). Check that a node
  can see its GPU, and on `dgx`/`dgxh100` that your build supports it:
  `srun -p teaching -c 2 --gpus=1 -t 5 .venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"`
- **Installing uv.** The snap package (`/snap/bin/uv`) fails with `cannot create user data
  directory ... Permission denied`, because snap only writes under `/home/<user>` and ROSIE homes
  are under `/home/ad.msoe.edu/`. Install a standalone copy instead and put `~/.local/bin` first
  on `PATH` in `~/.profile`, then open a new login shell:
  ```bash
  python3 -m venv /tmp/uvtool && /tmp/uvtool/bin/pip install uv && cp /tmp/uvtool/bin/uv ~/.local/bin/
  ```
- **VS Code over SSH.** With the workspace opened at `~`, the Python extension may activate
  another project's venv in new terminals (`echo $VIRTUAL_ENV` shows which). Open the project
  folder itself, or select its `.venv/bin/python` as the interpreter.

## Writing a batch script

Write one generic script per **resource type** (one GPU, CPU only, a whole node), not one per
experiment. The script fixes the resources; the entry point, config and overrides are arguments.
Before writing one, look in the project's `slurm/` folder: the type you need may exist. Add a new
type only when no existing one fits, even after overriding resources on the command line.

```bash
#!/bin/bash
# slurm/gpu.sbatch: any Python entry point on one GPU. Account comes from $SBATCH_ACCOUNT.
#   sbatch -J <experiment> slurm/gpu.sbatch <entry point>.py [args ...]
#SBATCH --partition=teaching
#SBATCH --cpus-per-task=8          # hyperthreads: 8 = 4 physical cores
#SBATCH --gpus=1
#SBATCH --time=1-00:00:00          # fits every account's limit; raise with -t if yours allows
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
.venv/bin/python "$@"
```

- Submit from the project root. Name the job after the experiment with `-J`, so the log is
  `slurm_logs/<experiment>-<job id>.out`.
- Command-line options override the script's: `sbatch -t 3-00:00:00 -c 16 slurm/gpu.sbatch ...`.
  Options go before the script name; everything after it goes to Python.
- Never put `#SBATCH --account` in a shared script; it breaks for anyone with another account.
- Slurm doesn't create the `--output` directory, and the job fails at once with no log if it is
  missing. Keep `slurm_logs/` in the repo with a `.gitkeep`, or `mkdir -p slurm_logs` first.
- Keep `*.sbatch` and `*.sh` at LF line endings (`.gitattributes`: `*.sbatch text eol=lf`). A
  script saved with Windows line endings fails on ROSIE with `\r: command not found`.
- `sbatch --wrap` runs its command under `sh`, which has no `source`. Call the venv's Python
  directly: `sbatch --wrap ".venv/bin/python <script> ..."`.
- Files in `/tmp` on the login node (including an agent's scratchpad) are not visible on compute
  nodes. Keep scripts under the home directory, or pipe one in: `srun ... bash < script.sh`.
- Ask for what the job uses. A single-process GPU job rarely needs more than 8 CPUs; take a whole
  node (`--exclusive`) only for many CPU workers.

## Long runs: resuming and chaining

A job ends at its time limit or on a node fault. For runs that may outlast one job:

- Checkpoint everything needed to continue (weights, optimizer, schedulers, step count, RNG
  state) every few minutes to an hour, into the run's own directory.
- Resume into the same directory, so logs and metrics carry on.
- Queue the next leg behind the current one: `sbatch --dependency=afterany:<job id> ...`.
  Use `afterok` to start a follow-up (e.g. evaluation) only when the previous job succeeded.

## Monitoring

```bash
squeue -u $USER -o "%.10i %.20j %.9P %.18a %.8T %.10M %.10l %R"  # jobs, account, time used and limit
tail -f slurm_logs/<job name>-<job id>.out                     # live log
sacct -j <job id> --format=JobID,Elapsed,TotalCPU,MaxRSS,State # after (or during) a job
scancel <job id>
```

There is no `seff` on ROSIE; use `sacct`. The last column of `squeue` gives the reason a job is
pending (`Priority`, `Resources`, `QOSMaxJobsPerUserLimit`).

**TensorBoard** (or any web UI) runs on a compute node, not the login node. Start it in a job,
then forward the port: VS Code's port forwarding, or `ssh -L <port>:<node>:<port> <user>@dh-mgmt3`.

```bash
srun -p teaching -c 2 -t 8:00:00 .venv/bin/tensorboard --logdir <dir> --host 0.0.0.0 --port <port>
```
