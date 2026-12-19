"""Forced ZTF photometry of the in_pstarr candidates and their re-judging (`rejudge_forced`).
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd

from Extracting.field_tables import BANDS
from Filtering.filters import (CATALOG, SIGMA_BOUNDARY, annotate_outcomes, assign_catalogs, _attach, cut_bands, Cuts,
    floor_err, floor_snr, judge_bands, quality_waterfall, ztf_detected, ztf_forced)
from Filtering.envelope import annotate_sigma

PSF_STAR_SNR = (30.0, 500.0)      # catalog S/N plateaus near 45 brighter than ~18.5 mag (DAOPhot error ~ chi), so 30 keeps every bright star
PSF_STAR_CHI, PSF_STAR_SHARP = 1.2, 0.1
PSF_STAR_ISOLATION = 8.0          # arcsec; in_both has no isolation cut of its own
PSF_STAR_NAN_DIST = 13.0          # px from a masked pixel: a clean 25 px stamp


def psf_stars(src: pd.DataFrame, wf_in_both: 'Waterfall') -> Dict[str, np.ndarray]:
    """Per band, the stars each image's ePSF is built from: in_both point sources still two-sided after the confident
    checks, with S/N in PSF_STAR_SNR, inside the tight chi / sharp locus, isolated and clear of masked pixels."""
    reach = wf_in_both.mask(wf_in_both.groups.index('population') - 1)            # the last confident step
    point = src.point_source.values & (src.catalog.values == 0)
    lo, hi = PSF_STAR_SNR
    return {b: reach[b] & point & (src[f'{b}_ztf_snr'].values >= lo) & (src[f'{b}_ztf_snr'].values <= hi)
               & (src[f'{b}_ztf_chi'].values <= PSF_STAR_CHI) & (np.abs(src[f'{b}_ztf_sharp'].values) <= PSF_STAR_SHARP)
               & (src.nearest_other_arcsec.values > PSF_STAR_ISOLATION) & (src[f'{b}_ztf_nan_dist'].values > PSF_STAR_NAN_DIST)
            for b in BANDS}


def forced_targets(src: pd.DataFrame, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Per band, the `rows` where a forced ZTF fit can test the limit: PS1 compared against the ZTF limit and ZTF
    measured nothing. A point source is then judged on the forced magnitude; an extended object's forced detection
    only drops the band (ZTF has a source there but no Kron)."""
    return {b: rows & (src[f'{b}_cat'].values == 2) & ~ztf_detected(src, b) for b in BANDS}


def apply_forced(src: pd.DataFrame, phot: pd.DataFrame) -> pd.DataFrame:
    """Writes each forced fit (`Extracting.psf.forced_ztf`) into the ZTF side of its (row, band) as an ordinary ZTF
    measurement: `{b}_ztf_psf`, error and S/N (with the ERR_FLOOR_MAG floor), flags 0, `{b}_ztf_forced` True. A flux
    <= 0 has no magnitude, so the band is L and the limit stands in."""
    src = src.copy()
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        p = phot[(phot.band == b) & np.isfinite(phot.snr)]
        i = src.index.get_indexer(p.index)
        for col, v in ((f'{b}_ztf_psf', p.mag.values), (f'{b}_ztf_psf_err', floor_err(p.mag_err.values)), (f'{b}_ztf_snr', floor_snr(p.snr.values)),
                       (f'{b}_ztf_flags', 0), (f'{b}_ztf_chi', np.nan), (f'{b}_ztf_sharp', np.nan), (f'{b}_ztf_forced', True)):
            src.iloc[i, src.columns.get_loc(col)] = v
    return src


FORCED_BRIGHTER_STEP = f'forced ZTF flux not brighter than PS1 by > {SIGMA_BOUNDARY:.0f}σ'


def forced_brighter(src: pd.DataFrame) -> np.ndarray:
    """Objects a forced ZTF flux makes brighter than PS1 by more than SIGMA_BOUNDARY in some band, at any S/N. ZTF's
    catalog has nothing there, so the flux is a neighbour's light and not a brightening: the object is dropped."""
    return np.logical_or.reduce([ztf_forced(src, b) & (src[f'{b}_sigma'].values < -SIGMA_BOUNDARY) for b in BANDS])


FORCED_COLS = ('flux', 'flux_err', 'snr', 'chi', 'nearest_arcsec', 'corr')     # of `forced_ztf`, stored as `{b}_ztf_forced_<name>`; the magnitude goes in `{b}_ztf_psf` (`apply_forced`)


def rejudge_forced(field_id: int, src: pd.DataFrame, candidates: Dict[str, pd.DataFrame], envelopes,
                   cuts: Cuts = Cuts(), data_dir: Optional[str] = None, n_jobs: Optional[int] = None):
    """Step 8: forced ZTF photometry of the in_pstarr candidates (`Extracting.psf.forced_ztf`), each then re-sorted
    (`assign_catalogs`) and re-judged (`cut_bands`, `judge_bands`) with the field's envelopes and morphology unchanged.
    Returns (src, candidates, phot): `src` with the fit columns and the re-judged rows' new catalog and `outcome`
    (prefixed 'forced ZTF: '); `candidates` with the in_pstarr rows replaced by the survivors."""
    from Extracting.psf import forced_ztf
    rows = np.zeros(len(src), bool); rows[src.index.get_indexer(candidates['in_pstarr'].index)] = True
    targets = forced_targets(src, rows)
    phot = forced_ztf(field_id, src, targets, data_dir, n_jobs)
    cols = {}
    for b in BANDS:
        p = phot[phot.band == b].reindex(src.index)
        for c in FORCED_COLS:
            cols[f'{b}_ztf_forced_{c}'] = p[c].values
    src = _attach(src, cols)
    sub = apply_forced(src[rows], phot)
    sub = annotate_sigma(assign_catalogs(sub, cuts, point=sub.point_source.values), envelopes)   # a forced PSF magnitude must not change the morphology
    wfs = {'all': quality_waterfall(sub, cuts)}
    new = {}
    for c in CATALOG:
        wf, reach = cut_bands(sub, c, cuts)
        reach = {b: reach[b] & ~forced_brighter(sub) for b in BANDS}
        wf.add(FORCED_BRIGHTER_STEP, reach, 'confident')
        new[wf.catalog] = judge_bands(sub, wf, reach, cuts); wfs[wf.catalog] = wf
    sub = annotate_outcomes(sub, wfs, new)
    sub['outcome'] = pd.Categorical('forced ZTF: ' + sub.outcome.astype(str))
    keep = [c for c in sub.columns if c in src.columns]
    src = src.copy()
    for c in keep:                                                         # categoricals: widen before writing the new labels in
        if isinstance(src[c].dtype, pd.CategoricalDtype):
            src[c] = src[c].astype(object)
        src.loc[sub.index, c] = sub[c].values
    for b in BANDS:
        src[f'{b}_ztf_forced'] = False
        src.loc[sub.index, f'{b}_ztf_forced'] = sub[f'{b}_ztf_forced'].values
    for c in [f'{b}_dropped_by' for b in BANDS] + ['outcome']:
        src[c] = pd.Categorical(src[c])
    out = {name: cand for name, cand in candidates.items()}
    out['in_pstarr'] = candidates['in_pstarr'].iloc[:0]
    for name, cand in new.items():
        cand = src.loc[cand.index].assign(catalog=name, n_big_dmag_bands=cand.n_big_dmag_bands.values)
        out[name] = pd.concat([out[name], cand]) if len(cand) else out[name]
    for name in out:                                                       # every candidate table carries the forced columns
        out[name] = src.loc[out[name].index].assign(catalog=name, n_big_dmag_bands=out[name].n_big_dmag_bands.values)
    return src, out, phot
