"""PanSTARRS DR2 light curves, in bulk, from the MAST CasJobs Detection table.

A cone, not the pipeline's object ids
-------------------------------------
Every PS1 object within `MATCH_RADIUS_ARCSEC` of the source position contributes its detections. The ids the filter
carries are stack objects only, and PS1 files single-epoch detections it did not associate with a stack object under
objects of their own: in a 280-source sample, 41 of 280 sources had such an object within 1". `objID` and
`sep_arcsec` are kept on every raw row, so a point can be traced to the object it came from.

The sanctioned CasJobs pattern
------------------------------
Upload the positions to MyDB, run the join INTO MyDB, download, drop both tables. From MAST's own guidance:

* **Always give JOIN an ON clause**, or CasJobs attempts a cross product that fills MyDB.
* **Write results INTO MyDB, then download**: a directly returned result of this size exceeds the CasJobs limit.
* **submit()/monitor(), not quick()**, which is for queries under a minute.

Stored raw, reduced at render time
----------------------------------
The magnitude conversion (psfFlux in Jy, AB zero point 8.9) is lossless so it happens here; the `infoFlag` cuts are
lossy, so the flags are stored and the cut is registered in `_base.RENDER_TIME_REDUCTIONS`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from source_db.lightcurves import _base  # noqa: E402
from source_db.paths import RAW_DIR  # noqa: E402

SURVEY = 'panstarrs'

MATCH_RADIUS_ARCSEC = 1.5   # the shared match radius (source_db.constants.MATCH_RADIUS_ARCSEC)

# From the PS1 `Filter` table, not guessed.
FILTERID_TO_BAND = {1: 'g', 2: 'r', 3: 'i', 4: 'z', 5: 'y'}

# psfFlux is in Janskys; 8.9 is the AB zero point.
AB_ZERO_POINT = 8.9

# One CasJobs job per chunk: bounds a failure to one chunk and keeps each result table well inside MyDB limits.
CHUNK_SIZE = 40_000

DETECTION_COLUMNS = ['objID', 'obsTime', 'filterID', 'psfFlux', 'psfFluxErr', 'kronFlux', 'kronFluxErr',
                     'infoFlag', 'infoFlag2', 'zp']


def _positions(limit: Optional[int] = None) -> pd.DataFrame:
    """`source_uuid`, `ra`, `dec` of every source."""
    from source_db.paths import DEFAULT_OUT_DIR
    df = pd.read_parquet(Path(DEFAULT_OUT_DIR) / 'sources.parquet', columns=['source_uuid', 'ra', 'dec'])
    return df.head(limit) if limit else df


def _run(upload, sql_for, chunk_id: str) -> pd.DataFrame:
    """Upload a table, run the join INTO MyDB, download, drop both tables."""
    from Downloading.casjobs import MASTCASJOBS

    up, res = f'lt_cone_{chunk_id}', f'lt_det_cone_{chunk_id}'
    for t in (up, res):
        try:
            MASTCASJOBS.drop_table_if_exists(t)
        except Exception:
            pass
    MASTCASJOBS.upload_table(up, upload)
    MASTCASJOBS.monitor(MASTCASJOBS.submit(sql_for(up, res), task_name=f'lt_ps1_cone_{chunk_id}'))
    try:
        out = MASTCASJOBS.get_table(res, format='CSV').to_pandas()
    finally:
        for t in (up, res):
            try:
                MASTCASJOBS.drop_table_if_exists(t)
            except Exception:
                pass
    return out


def fetch_chunk(sub: pd.DataFrame, chunk_id: str, radius_arcsec: float = MATCH_RADIUS_ARCSEC) -> pd.DataFrame:
    """Detections of every PS1 object within the cone of each source.

    fGetNearbyObjEq takes its radius in *arcminutes* and returns `distance` in arcminutes too. `idx` carries each row
    back to its source_uuid, which avoids sending a 36-char string column through CasJobs.
    """
    from astropy.table import Table
    cols = ', '.join(f'd.{c}' for c in DETECTION_COLUMNS)
    up_tab = Table({'idx': np.arange(len(sub), dtype=np.int64),
                    'ra': sub.ra.to_numpy(float),
                    'dec': sub.dec.to_numpy(float)})
    out = _run(up_tab,
               lambda up, res: (f'SELECT o.idx, nb.distance * 60 AS sep_arcsec, {cols} INTO mydb.[{res}] '
                                f'FROM mydb.[{up}] o '
                                f'CROSS APPLY fGetNearbyObjEq(o.ra, o.dec, {radius_arcsec / 60.0}) nb '
                                f'JOIN Detection d ON d.objID = nb.objID'),
               chunk_id)
    if out.empty:
        return out
    out['source_uuid'] = sub.source_uuid.to_numpy()[out['idx'].astype(int).to_numpy()]
    return out.drop(columns=['idx'])


def fetch(limit: Optional[int] = None, raw_dir: Path = RAW_DIR,
          chunk_size: int = CHUNK_SIZE, resume: bool = True) -> dict:
    positions = _positions(limit)
    todo = _base.pending_chunks(SURVEY, positions, chunk_size, raw_dir, resume)
    print(f'{SURVEY}: {len(positions):,} sources, {len(todo)} chunks to do ({MATCH_RADIUS_ARCSEC}" cone)', flush=True)

    t0 = time.time()
    n = 0
    for cid, sub in todo:
        t1 = time.time()
        df = fetch_chunk(sub, cid)
        _base.write_raw(SURVEY, cid, df, raw_dir=raw_dir, n_sources=len(sub))
        _base.write_coverage(SURVEY, cid, sub.source_uuid, raw_dir=raw_dir)
        n += len(df)
        print(f'  chunk {cid}: {len(sub):,} sources -> {len(df):,} detections '
              f'[{(time.time() - t1) / 60:.1f} min]', flush=True)
    print(f'{SURVEY}: {n:,} detections in {(time.time() - t0) / 60:.1f} min',
          flush=True)
    return {'survey': SURVEY, 'n_rows': n, 'seconds': time.time() - t0}


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Detection rows -> the shared light-curve schema.

    obsTime is MJD at exposure midpoint (TAI, not UTC -- the ~37 s offset is
    far below anything that matters for these light curves).
    """
    if raw.empty:
        return _base.empty_lightcurves()
    flux = raw['psfFlux'].to_numpy(float)
    ferr = raw['psfFluxErr'].to_numpy(float)
    ok = np.isfinite(flux) & (flux > 0) & (ferr > 0)        # PS1 writes -999 for no value: no flux, or no error to weight it by
    sub = raw[ok]
    flux, ferr = flux[ok], ferr[ok]
    mag = AB_ZERO_POINT - 2.5 * np.log10(flux)
    out = pd.DataFrame({
        'source_uuid': sub['source_uuid'].astype('string'),
        'survey': pd.array([SURVEY] * len(sub), dtype='string'),
        # CasJobs CSVs can return filterID as strings: coerce before mapping.
        'band': (pd.to_numeric(sub['filterID'], errors='coerce')
                 .astype('Int64').map(FILTERID_TO_BAND).astype('string')),
        'mjd': sub['obsTime'].astype('float64'),
        'mag': mag,
        'magerr': 2.5 / np.log(10) * ferr / flux,
        'snr': flux / ferr,
        'catalog_id': sub['objID'].astype('string'),
    })
    kron, kerr = sub['kronFlux'].to_numpy(float), sub['kronFluxErr'].to_numpy(float)
    has_kron = np.isfinite(kron) & (kron > 0) & (kerr > 0)             # NaN where PS1 has no Kron flux for the epoch
    with np.errstate(invalid='ignore', divide='ignore'):
        out['kron_mag'] = np.where(has_kron, AB_ZERO_POINT - 2.5 * np.log10(kron), np.nan)
        out['kron_magerr'] = np.where(has_kron, 2.5 / np.log(10) * kerr / kron, np.nan)
    out['infoFlag'] = sub['infoFlag'].to_numpy()
    out['infoFlag2'] = sub['infoFlag2'].to_numpy()
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--chunk-size', type=int, default=CHUNK_SIZE)
    ap.add_argument('--raw-dir', type=Path, default=RAW_DIR)
    a = ap.parse_args()
    fetch(limit=a.limit, raw_dir=a.raw_dir, chunk_size=a.chunk_size)
