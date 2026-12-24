"""The PS1 DR2 stack catalog, from our mirror of MAST's HATS `stack_object` table, reduced to one row per object.

The mirror (panstarrs/stack_object on the lab share; see its README) keeps every stack measurement: an object in a
skycell overlap, or measured on several stack images, has one row per measurement, and a band can be forced
(`{b}infoFlag2 & 4`) in one row and detected in another. PS1's database also splits some sources into two objIDs a
fraction of an arcsecond apart, typically one holding the g, r, i stack photometry and the other most of the
single-epoch detections (2,342 pairs within 0.5" on field 860); objIDs within MERGE_ARCSEC of each other are treated as
one object here (`_groups`), so "object" below means such a group, named by the objID of its best row. Each partition
is cleaned on its own -- all rows of an objID share its position and so its partition (a pair straddling a partition
boundary is not merged) -- in three steps:

  1. drop repeated `uniquePspsSTid` (one stack row MAST joined to two ObjectThin records with the same objID);
  2. object-level columns from the object's best row: a row from the object's primary skycell first, then the most
     detected bands, then the highest S/N in any band;
  3. each band from its own best row. An object with several stack rows has a measurement of the band in each (all
     published by PS1), and the first rule that tells them apart decides:
       a. PS1's adopted measurement: in each band PS1 marks one row's measurement (STACK_PHOT_SRC) as the object's
          stack photometry there;
       b. a detection before a forced measurement;
       c. a forced measurement before none (MISSING in that band);
       d. a measurement on the primary stack (that band's STACK_PRIMARY);
       e. the higher S/N of a detection in the band;
       f. the lower `uniquePspsSTid`, so the choice is reproducible.

"Primary" and "used for the stack photometry" come from PS1's per-band `{b}infoFlag3` bits STACK_PRIMARY (0x00010000,
"This stack measurement is in the primary skycell") and STACK_PHOT_SRC (0x00020000, "This measurement supplied the
stack photometry"), as defined in the IPP DR2 flag table, Detection Flags 3
(https://svn.pan-starrs.ifa.hawaii.edu/trac/ipp/wiki/DR2Flags). The `primaryDetection` column is not used:
Flewelling et al. 2020 (ApJS 251, 7, "The Pan-STARRS1 Database and Data Products", arXiv:1612.05243, in the
StackObjectThin table description and its schema) state that "the fields StackObjectThin.primaryDetection and
StackObjectThin.bestDetection are incorrectly set for DR1 and DR2. A coding error resulted in these bits being set
based on the wrong input fields." Selecting stack rows by these infoFlag3 bits instead follows e.g. arXiv:2510.15836
(both bits required) and Cañameras et al. 2020 (HOLISMOKES II, arXiv:2004.13048). In a field-860 partition every object has a
STACK_PHOT_SRC row in each band, and the previous primaryDetection-based choice differed from it for 0.3-0.5% of
objects per band.

PS1 writes MISSING (-999) wherever it has no value, in float and integer columns alike: a band a stack row did not
measure has -999 magnitudes and fluxes, and also -999 in its flag columns (`{b}infoFlag`, `{b}infoFlag2`,
`{b}infoFlag3`) and its `{b}nFrames`. In float columns it becomes NaN here (`_missing_to_nan`), so no magnitude is
ever -999. Integer columns keep it, as PS1 wrote it, and are read only through `flag_set` (a missing flag sets no
bit: -999's two's complement, 0xFFFFFC19, has nearly every bit set, STACK_PRIMARY and STACK_PHOT_SRC among them) and
`count` (a missing count is not a number). Forced measurements are kept, with `{b}_detected` False. An object's
position (`ra`, `dec`) is its stack position, which matches ZTF better than the mean position fainter than r ~ 20.5
(the mean rests on a few noisy single-epoch detections there); the mean position stands in where there is no stack
position, and both are kept as columns.
"""
import glob
import os
from functools import lru_cache
from typing import List, Optional, Sequence

import hpgeom
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .utils import chord, get_data_path, sky_xyz

BANDS = ('g', 'r', 'i')
OBJECT_COLS = ['objID', 'raMean', 'decMean', 'raMeanErr', 'decMeanErr', 'raStack', 'decStack', 'raStackErr',
               'decStackErr', 'epochMean', 'qualityFlag', 'objInfoFlag', 'primaryDetection', 'nStackObjectRows',
               'nStackDetections', 'nDetections', 'ng', 'nr', 'ni', 'projectionID', 'skyCellID']
BAND_COLS = ['PSFMag', 'PSFMagErr', 'PSFFlux', 'PSFFluxErr', 'KronMag', 'KronMagErr', 'KronFlux', 'KronFluxErr',
             'KronRad', 'infoFlag', 'infoFlag2', 'infoFlag3', 'psfQfPerfect', 'ExtNSigma', 'nFrames', 'psfChiSq', 'sky',
             'Epoch']
FORCED = 4                              # infoFlag2 bit: measured at a position detected in other bands
STACK_PRIMARY = 0x00010000              # infoFlag3 bit: this stack measurement is in the primary skycell
STACK_PHOT_SRC = 0x00020000             # infoFlag3 bit: this measurement supplied the stack photometry
DEFECT, PEAK_ON_SPIKE, SATSTAR = 2048, 1 << 29, 128                     # infoFlag bits
ON_SPIKE, ON_STARCORE, ON_BURNTOOL, SATSTAR_PROFILE = 8, 16, 32, 4096   # infoFlag2 bits
BAD_STACK, SUSPECT_STACK = 128, 64      # qualityFlag bits
MISSING = -999                          # PSPS's no-value marker, in float and integer columns (see the module docstring)
MAG_PER_INV_SNR = 2.5 / np.log(10)      # dm = 2.5/ln(10) sigma_F/F: a magnitude error per unit 1/(S/N) (`mag_err`)
MERGE_ARCSEC = 0.5                      # PS1 objects this close are one source its database split in two (PS1 itself groups detections within 1"; stack seeing ~1.1"): field 860 has 2,342 such pairs, often one with the g, r, i stack photometry and one with none


# PS1 3pi depths, from Chambers et al. 2016, "The Pan-STARRS1 Surveys", arXiv:1612.05560 (v4):
#   - Table 11 ("3pi Steradian Survey Characteristics"): "5sigma single epoch" g 22.0, r 21.8, i 21.5 and "5sigma stack
#     limit" g 23.3, r 23.2, i 23.1 mag; the abstract calls the latter "the mean 5sigma point source limiting
#     sensitivities in the stacked 3pi Steradian Survey". A sky mean, kept as a reference line for the review notebooks;
#     the pipeline's limit is each stack's own injection-recovery (below).
STACK_5SIG = {'g': 23.3, 'r': 23.2, 'i': 23.1}


# ----------------------------------------------------------------------------------------------- injection recovery

# PS1's own injection-recovery test of every deep stack (Flewelling et al. 2020, ApJS 251, 7, StackDetEffMeta): nInjected
# fake PSF sources per bin at 13 offsets from magref (= StackMeta.detectionThreshold, about the 50% point), countsNN of
# them recovered by psphot's detection in that stack. One row per skycell and filter.
DETEFF_OFFSETS = [f'offset{i:02d}' for i in range(1, 14)]
DETEFF_COUNTS = [f'counts{i:02d}' for i in range(1, 14)]
DETEFF_QUERY = ("select m.stackImageID, m.projectionID, m.skyCellID, m.filterID, m.crval1, m.crval2, m.nP2Images, m.detectionThreshold, "
                "e.magref, e.nInjected, " + ', '.join(f'e.{o}, e.{c}' for o, c in zip(DETEFF_OFFSETS, DETEFF_COUNTS)) +
                " from StackMeta m join StackDetEffMeta e on e.stackImageID = m.stackImageID "
                "where m.stackTypeID = 1 and m.filterID <= 3 and m.projectionID >= {lo} and m.projectionID < {hi}")
DETEFF_PROJCELLS = (635, 2644)         # projection cells of the 3pi deep stacks, [lo, hi)
DETEFF_CHUNK = 100                     # projection cells per quick query (~30k rows, ~4 s; 300 exceeds the quick-job memory limit)
FILTER_BAND = {1: 'g', 2: 'r', 3: 'i'}


def deteff_path(data_dir: Optional[str] = None) -> str:
    return os.path.join(data_dir or get_data_path(), 'ps1', 'stack_deteff_gri.parquet')


def fetch_stack_deteff(path: Optional[str] = None, retries: int = 5) -> pd.DataFrame:
    """Download every 3pi deep gri stack's injection-recovery row (DETEFF_QUERY, ~600k rows) from MAST CasJobs to
    `deteff_path`, as quick queries over DETEFF_CHUNK projection cells at a time (the long-job queue can sit for
    hours; MAST's connection drops now and then, hence `retries` per chunk). Returns the table as `stack_deteff`
    reads it."""
    import time
    from Downloading.casjobs import MASTCASJOBS as J
    path = path or deteff_path()
    parts = []
    for lo in range(DETEFF_PROJCELLS[0], DETEFF_PROJCELLS[1], DETEFF_CHUNK):
        for attempt in range(retries):
            try:
                parts.append(J.quick(DETEFF_QUERY.format(lo=lo, hi=lo + DETEFF_CHUNK), task_name='stack_deteff').to_pandas()); break
            except Exception as e:                         # a dropped connection or a busy server
                if attempt == retries - 1:
                    raise
                time.sleep(30)
    df = pd.concat(parts, ignore_index=True)
    df['band'] = df.filterID.astype(int).map(FILTER_BAND)
    for c in ('projectionID', 'skyCellID', 'filterID', 'nP2Images', 'nInjected'):
        df[c] = df[c].astype(int)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path + '.part'); os.replace(path + '.part', path)
    stack_deteff.cache_clear()
    return df


@lru_cache(maxsize=None)
def stack_deteff(path: Optional[str] = None) -> pd.DataFrame:
    """The downloaded injection-recovery table (`fetch_stack_deteff`), one row per deep stack."""
    return pd.read_parquet(path or deteff_path())


def recovery_mag(table: pd.DataFrame, completeness: float) -> np.ndarray:
    """Each stack's magnitude at recovered fraction `completeness`: magref plus the offset interpolated linearly
    between the first bin whose fraction falls below it and the bin before. NaN where the fraction is below it already
    in the brightest bin, or never falls below it."""
    o = table[DETEFF_OFFSETS].to_numpy(float)
    f = table[DETEFF_COUNTS].to_numpy(float) / table.nInjected.to_numpy(float)[:, None]
    below = f < completeness
    i = below.argmax(axis=1)
    ok = below.any(axis=1) & (i > 0)
    rows, i0, i1 = np.arange(len(table)), np.clip(i - 1, 0, None), i
    with np.errstate(divide='ignore', invalid='ignore'):
        off = o[rows, i0] + (f[rows, i0] - completeness) / (f[rows, i0] - f[rows, i1]) * (o[rows, i1] - o[rows, i0])
    return np.where(ok, table.magref.to_numpy(float) + off, np.nan)


@lru_cache(maxsize=None)
def _recovery_lookup(completeness: float, path: Optional[str]) -> pd.Series:
    t = stack_deteff(path)
    code = t.filterID.to_numpy(np.int64) * 10_000_000 + t.projectionID.to_numpy(np.int64) * 100 + t.skyCellID.to_numpy(np.int64)
    return pd.Series(recovery_mag(t, completeness), index=code).groupby(level=0).first()    # a stack rebuilt twice: one row


def stack_recovery_mag(b: str, projcell: np.ndarray, skycell: np.ndarray, completeness: float, path: Optional[str] = None) -> np.ndarray:
    """The band-b deep stack's `recovery_mag` at `completeness` for each (projection cell, skycell); NaN where no
    stack has an injection row, or the cell is -1."""
    filt = {v: k for k, v in FILTER_BAND.items()}[b]
    proj, cell = np.asarray(projcell, np.int64), np.asarray(skycell, np.int64)
    out = _recovery_lookup(completeness, path).reindex(filt * 10_000_000 + proj * 100 + cell).to_numpy(float)
    return np.where((proj >= 0) & (cell >= 0), out, np.nan)


def stack_dir(path: Optional[str] = None) -> str:
    """The mirror's dataset/ directory: `path`, else $PS1_STACK_DIR, else <data>/ps1_stack/dataset."""
    return path or os.environ.get('PS1_STACK_DIR') or os.path.join(get_data_path(), 'ps1_stack', 'dataset')


def partition_files(ra: np.ndarray, dec: np.ndarray, directory: Optional[str] = None) -> List[str]:
    """The mirror's partition files containing any of these positions."""
    directory = stack_dir(directory)
    files = glob.glob(os.path.join(directory, 'Norder=*', 'Dir=*', 'Npix=*.parquet'))
    have = {(int(f.split('Norder=')[1].split('/')[0]), int(f.split('Npix=')[1].split('.')[0])): f for f in files}
    wanted = set()
    for order in {o for o, _ in have}:
        wanted |= {(order, int(p)) for p in np.unique(hpgeom.angle_to_pixel(2 ** order, ra, dec, nest=True))}
    return sorted(have[k] for k in wanted & set(have))


def is_missing(values) -> np.ndarray:
    """Where PS1 has no value: MISSING, or NaN (a float column after `_missing_to_nan`, or no PS1 row at all)."""
    v = np.asarray(values)
    return (v == MISSING) | np.isnan(v) if v.dtype.kind == 'f' else v == MISSING


def flag_set(values, bit: int) -> np.ndarray:
    """Whether `bit` is set in a PS1 flag column (`infoFlag`, `infoFlag2`, `infoFlag3`, `qualityFlag`, `objInfoFlag`).
    A missing value sets no bit. The only way any code here should test a PS1 flag."""
    v = np.asarray(values)
    miss = is_missing(v)
    return ~miss & ((np.where(miss, 0, v).astype(np.int64) & bit) != 0)


def count(values, fill: float = np.nan) -> np.ndarray:
    """A PS1 count column (`nFrames`, `nStackDetections`, `nDetections`, `ng`, ...) as floats, `fill` where missing."""
    v = np.asarray(values)
    return np.where(is_missing(v), fill, v.astype(float))


def mag_err(values) -> np.ndarray:
    """PS1's `PSFMagErr` / `KronMagErr` as a magnitude error. psphot writes 1/(S/N) = sigma_F/F there (IPP
    psModules/src/objects/pmSourcePhotometry.c: `psfMagErr = 1.0 / SN`, and `psfFluxErr = psfFlux * psfMagErr`), not
    the magnitude error dm = 2.5/ln(10) sigma_F/F = MAG_PER_INV_SNR sigma_F/F that ZTF's catalogue and our own Kron
    photometry report. MISSING and NaN stay NaN."""
    v = np.asarray(values, float)
    return np.where(is_missing(v), np.nan, MAG_PER_INV_SNR * v)


def _missing_to_nan(rows: pd.DataFrame) -> pd.DataFrame:
    """MISSING -> NaN in the float columns (magnitudes, fluxes, positions, ...); integer columns keep it."""
    floats = [c for c in rows.columns if rows[c].dtype.kind == 'f']
    rows[floats] = rows[floats].mask(rows[floats] == MISSING)
    return rows


def _best(rows: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """One row per object (`group`): the first after sorting on `keys` (ascending), ties broken by uniquePspsSTid."""
    return rows.sort_values(['group', *keys, 'uniquePspsSTid'], kind='stable').drop_duplicates('group').set_index('group')


def _groups(rows: pd.DataFrame, radius_arcsec: float = MERGE_ARCSEC) -> np.ndarray:
    """Per row, the object it belongs to: its objID, or, for objIDs whose positions (stack, else mean) lie within the
    radius of each other, linked transitively, the smallest objID among them."""
    ids, first = np.unique(rows.objID.values, return_index=True)
    ra = rows.raStack.fillna(rows.raMean).values[first]; dec = rows.decStack.fillna(rows.decMean).values[first]
    pairs = cKDTree(sky_xyz(ra, dec)).query_pairs(chord(radius_arcsec), output_type='ndarray')
    _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids))), directed=False)
    smallest = pd.Series(ids).groupby(comp).transform('min').values
    return smallest[np.searchsorted(ids, rows.objID.values)]


def clean(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per object from a partition's stack measurements (see the module docstring for the rules); objIDs within
    MERGE_ARCSEC of each other are one object (`_groups`), named by the objID of its best row.

    Adds `n_rows` and `n_primary_rows` (rows with STACK_PRIMARY in any band they measured) and `n_objids` (objIDs merged into it)
    per object and, per band, `{b}_n_stack_det` (the object's stack rows that detected it in b: not forced, a finite flux,
    an error > 0), `{b}_n_single` (its single-exposure detections in b: PS1's `n{b}` summed over the objIDs merged into it,
    MISSING as 0; PS1's own `nStackDetections`, `nDetections` and `n{b}` are the best row's objID's alone), `{b}_detected`,
    `{b}_row` (the uniquePspsSTid the band came from) and `{b}_projcell` / `{b}_skycell` (that row's skycell: the
    bands of an object in a skycell overlap can come from different skycells). Objects keep PS1's names, with objID as `PanSTARR_ID`, and `ra`, `dec` are the stack position
    (the mean position where there is none)."""
    rows = _missing_to_nan(rows.drop_duplicates('uniquePspsSTid').reset_index(drop=True))
    rows['group'] = _groups(rows)
    for b in BANDS:
        rows[f'{b}_detected'] = ~flag_set(rows[f'{b}infoFlag2'], FORCED) & (rows[f'{b}PSFFluxErr'] > 0) & rows[f'{b}PSFFlux'].notna()
        rows[f'{b}_snr'] = (rows[f'{b}PSFFlux'] / rows[f'{b}PSFFluxErr']).where(rows[f'{b}_detected'])
    flag3 = {b: rows[f'{b}infoFlag3'].values for b in BANDS}
    rows['_not_primary'] = ~np.logical_or.reduce([flag_set(flag3[b], STACK_PRIMARY) for b in BANDS])
    rows['_neg_n_detected'] = -rows[[f'{b}_detected' for b in BANDS]].sum(axis=1)
    rows['_neg_snr'] = -rows[[f'{b}_snr' for b in BANDS]].max(axis=1).fillna(-np.inf)

    obj = _best(rows, ['_not_primary', '_neg_n_detected', '_neg_snr'])[OBJECT_COLS]
    counts = rows.assign(_primary=~rows._not_primary).groupby('group').agg(n_rows=('_primary', 'size'), n_primary_rows=('_primary', 'sum'),
                                                                          n_objids=('objID', 'nunique'))
    per_objid = rows.drop_duplicates(['group', 'objID'])                  # ObjectThin values: one per objID
    for b in BANDS:
        counts[f'{b}_n_stack_det'] = rows.groupby('group')[f'{b}_detected'].sum()
        counts[f'{b}_n_single'] = pd.Series(count(per_objid[f'n{b}'].values, fill=0), index=per_objid.index).groupby(per_objid.group).sum()
    parts = [obj, counts]
    for b in BANDS:
        rows['_not_phot_src'] = ~flag_set(flag3[b], STACK_PHOT_SRC)       # a. of the object's rows' measurements of b, the one PS1 adopted
        rows['_undetected'] = ~rows[f'{b}_detected']                      # b. a detection before a forced measurement
        rows['_unmeasured'] = ~(rows[f'{b}PSFFlux'].notna() & (rows[f'{b}PSFFluxErr'] > 0))   # c. PS1 wrote MISSING: nothing to take
        rows['_not_primary_b'] = ~flag_set(flag3[b], STACK_PRIMARY)       # d. measured on the primary stack in this band
        rows['_neg_band_snr'] = -rows[f'{b}_snr'].fillna(-np.inf)          # e. a detection's S/N (forced ones tie here)
        best = _best(rows, ['_not_phot_src', '_undetected', '_unmeasured', '_not_primary_b', '_neg_band_snr'])   # f. then uniquePspsSTid
        parts.append(best[[f'{b}{c}' for c in BAND_COLS] + [f'{b}_detected']]
                     .assign(**{f'{b}_row': best.uniquePspsSTid, f'{b}_projcell': best.projectionID, f'{b}_skycell': best.skyCellID}))
    out = pd.concat(parts, axis=1).reset_index(drop=True).rename(columns={'objID': 'PanSTARR_ID'})
    out.insert(1, 'ra', out.raStack.fillna(out.raMean))
    out.insert(2, 'dec', out.decStack.fillna(out.decMean))
    return out


def objects(ra: np.ndarray, dec: np.ndarray, directory: Optional[str] = None) -> pd.DataFrame:
    """The cleaned objects of every mirror partition containing any of these positions (whole partitions, so an object
    is cleaned the same way whichever field asks for it). An objID in two partitions -- only possible through step 1's
    duplicate join, whose two ObjectThin positions can straddle a boundary -- is kept once."""
    files = partition_files(ra, dec, directory)
    if not files:
        raise FileNotFoundError(f'no PS1 stack partitions for these positions in {stack_dir(directory)}')
    cat = pd.concat([clean(pq.ParquetFile(f).read().to_pandas()) for f in files], ignore_index=True)
    return cat.drop_duplicates('PanSTARR_ID').reset_index(drop=True)
