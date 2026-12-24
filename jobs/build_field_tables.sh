#!/bin/bash
# One field's source tables (python -m Extracting.field_tables) per array task.
#   FIELDS="293 294 345" sbatch --array=0-2 jobs/build_field_tables.sh      task i builds the i-th field of FIELDS
#   FIELD=860 sbatch -p test jobs/build_field_tables.sh                     one field (smoke test: ~22 min, 26 GB)
#   OVERWRITE=1 ...        rebuild the per-quadrant catalogs instead of reusing the cached ones
#   ... --dependency=afterany:<fetch job ids>   start once the downloads have ended
#
#SBATCH -J build_field_tables
#SBATCH -p shared
#SBATCH -c 8                       # measured on field 863: 62% CPU efficiency, 25.9 GB peak
#SBATCH --mem=30G
#SBATCH -t 0-01:30
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%A_%a.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${FIELDS:-}" ]; then
    FIELD=$(echo ${FIELDS} | tr ' ' '\n' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
fi
python3 -u -m Extracting.field_tables ${FIELD:?set FIELD or FIELDS} --n-jobs ${SLURM_CPUS_PER_TASK:-1} ${OVERWRITE:+--overwrite}
