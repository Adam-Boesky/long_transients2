#!/bin/bash
# The Gaia DR4 variable-AGN crossmatch table (python -m Downloading.gaia_vari_agn): downloads vari_agn, takes positions
# from the Gaia DR4 mirror, writes $LT_DATA/catalogs/gaia_vari_agn_slim.parquet. Rerun once the mirror is complete.
#   sbatch jobs/build_gaia_vari_agn.sh
#
#SBATCH -J build_gaia_vari_agn
#SBATCH -p test
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0-01:00
#SBATCH -o /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.out
#SBATCH -e /n/holystore01/LABS/berger_lab/Users/aboesky/long_transients2/logs/%x_%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/jobs/env.sh"

python3 -u -m Downloading.gaia_vari_agn
