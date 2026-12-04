#!/bin/bash
# Run any Python entry point on one GPU of a teaching node. Experiment-agnostic: the
# entry point, its config and overrides are all arguments. The Slurm account comes from
# your environment ($SBATCH_ACCOUNT; see the rosie-scheduling skill), so the script works
# whatever your ROSIE account is.
#
#   sbatch -J <experiment> slurm/gpu.sbatch scripts/<script>.py --config-name=<experiment> [key=value ...]
#
# Change resources on the command line, before the script name:
#   sbatch -J <experiment> -t 3-00:00:00 -c 16 slurm/gpu.sbatch ...
#
#SBATCH --partition=teaching
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: sbatch -J <experiment> slurm/gpu.sbatch <entry point>.py [args ...]" >&2
    exit 2
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), account $SLURM_JOB_ACCOUNT, $(date -Is)"
echo "python $*"

.venv/bin/python "$@"
