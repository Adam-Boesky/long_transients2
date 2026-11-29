#!/bin/bash
# Every field's Gaia DR3 table (astrometry match and bright-star mask), one parquet per field (tools/prefetch_gaia.py);
# resumable. One field is ~50-60 deg^2 in 1-deg tiles.
#   sbatch jobs/prefetch_gaia.sh                                the whole footprint (~485 fields)
#   FIELDS="345 370" sbatch jobs/prefetch_gaia.sh
#
#SBATCH -J prefetch_gaia
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 3-00:00
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python3 -u tools/prefetch_gaia.py ${FIELDS:+--fields ${FIELDS}}
