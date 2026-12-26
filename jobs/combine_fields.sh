#!/bin/bash
# Stack every field's filter output into $LT_DATA/combined/ (python -m Filtering.combine_fields); arguments pass through.
#   sbatch jobs/combine_fields.sh                      the whole footprint
#   sbatch jobs/combine_fields.sh --fields 552 600 --out-subdir combined_trial
#
#SBATCH -J combine_fields
#SBATCH -p test
#SBATCH -c 1
#SBATCH --mem=8G                   # not measured yet: ~300,000 candidate rows of 274 columns; set from seff after the first run
#SBATCH -t 0-00:30
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python3 -u -m Filtering.combine_fields "$@"
