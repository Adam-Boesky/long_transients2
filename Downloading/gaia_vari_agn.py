"""The Gaia DR4 catalogue of variable AGNs (Carnerero et al. 2026, arXiv:2612.02681) as a slim table keyed by source_id.

ESA publishes `vari_agn` without positions: one row per Gaia source with its variability parameters. None are needed:
the filter records each object's Gaia DR4 match (`gaia_source_id`), and the enrichment joins this table on it.

    python -m Downloading.gaia_vari_agn      # download vari_agn (187 MB), write the slim table (whole sky)

It writes <data>/catalogs/gaia_vari_agn_slim.parquet, which the enrichment reads from Data/catalogs/ on the machine
that builds the site; it needs no mirror, so it can run there.
"""
import glob
import io
import os
import time

import pandas as pd
import requests

from Downloading.gaia import RETRY_WAITS_S
from Extracting.utils import get_data_path

BULK = 'https://gaia-dr4.eu-1.cdn77-storage.com/Gaia/gdr4/Variability/VariAgn/'
VARIABILITY = ['fractional_variability_g', 'structure_function_index', 'qso_variability', 'non_qso_variability']   # the four mandatory parameters
PREFIX = 'gaia_vari_agn'


def raw_dir() -> str:
    return os.path.join(get_data_path(), 'gaia_dr4', 'vari_agn')


def slim_path() -> str:
    return os.path.join(get_data_path(), 'catalogs', f'{PREFIX}_slim.parquet')


def download(out: str) -> None:
    """Every vari_agn file, whole (187 MB in all); a file already on disk at its full size is skipped."""
    sizes = pd.read_csv(io.StringIO(requests.get(BULK + '_data_file_sizes.txt', timeout=120).text), sep='\t',
                        header=None, names=['path', 'bytes'])
    sizes['path'] = sizes.path.str.replace('./', '', n=1, regex=False)
    session = requests.Session()
    for row in sizes.itertuples():
        target = os.path.join(out, row.path.split('/')[1], os.path.basename(row.path))
        if os.path.exists(target) and os.path.getsize(target) == row.bytes:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        for wait in (*RETRY_WAITS_S, None):
            try:
                reply = session.get(BULK + row.path, timeout=300); reply.raise_for_status()
                if len(reply.content) != row.bytes:
                    raise IOError(f'{row.path}: got {len(reply.content)} of {row.bytes} bytes')
                break
            except Exception as error:
                if wait is None:
                    raise
                print(f'failed {row.path}: {error}; again in {wait} s', flush=True); time.sleep(wait)
        with open(target + '.part', 'wb') as handle:
            handle.write(reply.content)
        os.replace(target + '.part', target)
    print(f'vari_agn: {len(sizes)} files in {out}', flush=True)


def build(vari_agn: str, out_path: str) -> pd.DataFrame:
    """The slim table: every vari_agn source with VARIABILITY, columns prefixed with PREFIX (source_id included)."""
    slim = pd.concat([pd.read_parquet(f, columns=['source_id', *VARIABILITY])
                      for f in sorted(glob.glob(os.path.join(vari_agn, '*', '*.parquet')))], ignore_index=True)
    if slim.source_id.duplicated().any():
        raise ValueError('vari_agn lists a source_id twice')
    slim = slim.rename(columns={c: f'{PREFIX}_{c}' for c in slim.columns})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    slim.to_parquet(out_path + '.part', compression='zstd', index=False); os.replace(out_path + '.part', out_path)
    print(f'{len(slim):,} variable AGNs -> {out_path}', flush=True)
    return slim


def main():
    download(raw_dir())
    build(raw_dir(), slim_path())


if __name__ == '__main__':
    main()
