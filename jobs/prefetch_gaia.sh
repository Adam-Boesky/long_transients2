#!/bin/bash
# Every field's Gaia DR4 table (astrometry match and bright-star mask), cut from the DR4 mirror, one parquet per field
# (tools/prefetch_gaia.py); resumable. Reads only local files.
#   sbatch jobs/prefetch_gaia.sh                                the whole footprint (~485 fields)
#   FIELDS="345 370" sbatch jobs/prefetch_gaia.sh
#
#SBATCH -J prefetch_gaia
#SBATCH -p shared
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0-12:00
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python3 -u tools/prefetch_gaia.py ${FIELDS:+--fields ${FIELDS}}
