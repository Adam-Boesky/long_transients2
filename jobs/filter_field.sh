#!/bin/bash
# Filter one field per array task (python -m Filtering.filter_field) from its tables under $LT_DATA/fields/<field>/.
#   FIELDS="345 370" sbatch --array=0-1 jobs/filter_field.sh
#   ... --dependency=aftercorr:<build array id>   same FIELDS: each task starts when its own field's build ends
#   FIELD=345 sbatch -p test --mem=96G jobs/filter_field.sh      smoke test / memory measurement
#
#SBATCH -J filter_field
#SBATCH -p shared
#SBATCH -c 1                       # measured: about one core used; only the forced ZTF photometry is parallel
#SBATCH --mem=32G                  # 26G ran out on 1 of 24 pilot fields (sampled peaks reach 22.5 GB)
#SBATCH -t 0-01:00
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%A_%a.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${FIELDS:-}" ]; then
    FIELD=$(echo ${FIELDS} | tr ' ' '\n' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
fi
python3 -u -m Filtering.filter_field run ${FIELD:?set FIELD or FIELDS}
