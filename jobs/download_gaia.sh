#!/bin/bash
# Mirror Gaia DR4 gaia_source over the footprint (python -m Downloading.gaia), resumable: resubmit freely.
#   sbatch jobs/download_gaia.sh
#   GAIA_ARGS="--fields 860" sbatch -p test -t 0-01:00 jobs/download_gaia.sh      smoke test
#   Progress: python -m Downloading.gaia --status
#
#SBATCH -J download_gaia
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=2G                     # measured: 0.5 GB on the largest files
#SBATCH -t 1-00:00
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python3 -u -m Downloading.gaia ${GAIA_ARGS:-}
