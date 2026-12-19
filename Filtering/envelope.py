"""The dmag envelopes: per band and morphology, a rolling KDE of ZTF - PS1 over magnitude (`kde_envelopes`), and each
compared band's sigma against it (`annotate_sigma`).
"""
from typing import Dict, Optional, Tuple, Iterable, Union

import numpy as np
import pandas as pd
from astropy.table import Table
import astropy.units as u
from scipy.stats import norm

from Extracting.field_tables import BANDS
from source_db.constants import SIGMA_CAP
from Filtering.filters import (ENVELOPE_HALF_WINDOW, ENVELOPE_MAG_GRID, ENVELOPE_MIN_PER_ROW, ENVELOPE_MONOTONE_FROM,
    MORPHOLOGIES, _attach, compared_magnitudes, morphology)

def envelope_tables(src: pd.DataFrame, use: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Table]:
    """The two-sided bands per band in the old column schema, magnitudes already chosen by morphology; with `use`
    ({band: rows}), only those rows (the pipeline passes the bands that reach the |sigma| step)."""
    tabs = {}
    for b in BANDS:
        z, z_err, p, p_err = compared_magnitudes(src, b)
        rows = (src[f'{b}_cat'].values == 0) & np.isfinite(z) & np.isfinite(p) & (use[b] if use is not None else True)
        tabs[b] = Table({f'ZTF_{b}PSFMag': z[rows], f'ZTF_{b}PSFMagErr': z_err[rows], f'PSTARR_{b}PSFMag': p[rows], f'PSTARR_{b}PSFMagErr': p_err[rows]})
    return tabs


def rolling_median_mad(mag: np.ndarray, d: np.ndarray, mag_grid: np.ndarray = ENVELOPE_MAG_GRID,
                       half_window: float = ENVELOPE_HALF_WINDOW, min_per_row: int = ENVELOPE_MIN_PER_ROW) -> Tuple[np.ndarray, np.ndarray]:
    """(median, MAD-sigma) of `d` at each grid magnitude over the objects within `half_window` of it: the envelope's own
    rows and windows. A row with fewer than `min_per_row` objects takes the nearest measured row (`fill_unmeasured_rows`);
    NaN everywhere when no row is measured."""
    order = np.argsort(mag); mag_s, d_s = mag[order], d[order]
    lo, hi = np.searchsorted(mag_s, mag_grid - half_window), np.searchsorted(mag_s, mag_grid + half_window, side='right')
    rows = np.full((len(mag_grid), 2), np.nan)
    for i, (a, c) in enumerate(zip(lo, hi)):
        if c - a >= min_per_row:
            med = np.median(d_s[a:c]); rows[i] = med, 1.4826 * np.median(np.abs(d_s[a:c] - med))
    rows = fill_unmeasured_rows(rows)
    return rows[:, 0], rows[:, 1]


def clip_envelope_sample(src: pd.DataFrame, use: Dict[str, np.ndarray], k_mad: float = 5.0) -> Dict[str, np.ndarray]:
    """`use` ({band: rows}) restricted to two-sided bands, less those whose dmag is more than `k_mad` MAD-sigma from the
    rolling median at their magnitude (`rolling_median_mad`), iterated until none are. Removes the artefact and
    mismatch outliers that would otherwise set the envelope's edges."""
    out = {}
    for b in BANDS:
        z, _, p, _ = compared_magnitudes(src, b)
        keep = use[b] & (src[f'{b}_cat'].values == 0) & np.isfinite(z) & np.isfinite(p)
        mag, d = (z + p) / 2, z - p
        while True:
            idx = np.flatnonzero(keep)
            med, mad = rolling_median_mad(mag[idx], d[idx])
            if np.isnan(med).all():                              # too few objects for any row: nothing to clip against
                break
            bad = np.abs(d[idx] - np.interp(mag[idx], ENVELOPE_MAG_GRID, med)) > k_mad * np.interp(mag[idx], ENVELOPE_MAG_GRID, mad)
            if not bad.any():
                break
            keep[idx[bad]] = False
        out[b] = keep
    return out


def _row_edges(row: np.ndarray, dmag_grid: np.ndarray, levels: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray, float]:
    """(lower edges at -level sigma, upper edges at +level sigma, median) of one envelope row; NaNs for an empty row."""
    if not np.isfinite(row).all() or row.sum() <= 0:
        return np.full(len(levels), np.nan), np.full(len(levels), np.nan), np.nan
    cdf = np.cumsum(row) / row.sum()
    q = lambda p: np.interp(p, cdf, dmag_grid)
    return np.array([q(norm.cdf(-n)) for n in levels]), np.array([q(norm.cdf(n)) for n in levels]), q(0.5)


def _move_edges(row: np.ndarray, dmag_grid: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The row with its quantiles at the knots `old` moved to `new` (piecewise linear between knots, shifted beyond
    the outermost), returned as per-grid-step probabilities whose running sum is the new CDF."""
    cdf = np.cumsum(row) / row.sum()
    pad = dmag_grid[-1] - dmag_grid[0]
    back = np.interp(dmag_grid, np.r_[new[0] - pad, new, new[-1] + pad], np.r_[old[0] - pad, old, old[-1] + pad])
    return np.diff(np.interp(back, dmag_grid, cdf, left=0.0, right=1.0), prepend=0.0)


def fill_unmeasured_rows(kde_ys: np.ndarray) -> np.ndarray:
    """Every unmeasured row (all NaN) replaced by the nearest measured one: the previous measured row, or the first
    measured row for the unmeasured rows before it. Unchanged when no row is measured."""
    out = kde_ys.copy()
    measured = np.flatnonzero(~np.isnan(out).all(axis=1))
    if not len(measured):
        return out
    for i in range(len(out)):
        if i not in measured:
            out[i] = out[measured[measured < i].max() if (measured < i).any() else measured[0]]
    return out


def widen_faint_rows(kde_ys: np.ndarray, mag_grid: np.ndarray, dmag_grid: np.ndarray,
                     from_mag: float = ENVELOPE_MONOTONE_FROM, levels: Tuple[float, ...] = (3.0, 2.0, 1.0)) -> np.ndarray:
    """Fainter than `from_mag`, each +-1, 2, 3 sigma edge of a row moves out to its most extreme value in any brighter
    row, so the scatter never shrinks with magnitude. Unmeasured rows are filled first (`fill_unmeasured_rows`)."""
    out = fill_unmeasured_rows(kde_ys)
    lowest, highest = np.full(len(levels), np.inf), np.full(len(levels), -np.inf)
    for i in range(len(mag_grid)):
        lo, hi, med = _row_edges(out[i], dmag_grid, levels)
        if not np.isfinite(med):
            continue
        lowest, highest = np.minimum(lowest, lo), np.maximum(highest, hi)
        if mag_grid[i] > from_mag and ((lo > lowest).any() or (hi < highest).any()):
            out[i] = _move_edges(out[i], dmag_grid, np.r_[lo, med, hi[::-1]], np.r_[lowest, med, highest[::-1]])
    return out


class Envelope_KDE:
    """Rolling KDE envelope over the (mag, Δmag) plane for one band: `get_percentile` for plotting, `sigma` for judging."""

    def __init__(self, mag_grid: np.ndarray, dmag_grid: np.ndarray, kde_ys: np.ndarray):
        self.mag_grid = mag_grid
        self.dmag_grid = dmag_grid
        self.kde_ys = kde_ys  # shape (N_mag, N_dmag)

    def get_percentile(
        self,
        mag_grid: np.ndarray,
        percentile: Union[float, Iterable[float]],
    ) -> np.ndarray:
        """The dmag at `percentile` for each entry of `mag_grid`: 1-D for a scalar percentile, else of shape
        (len(percentiles), len(mag_grid))."""
        scalar = isinstance(percentile, (int, float, np.floating))
        percentiles = [percentile] if scalar else list(percentile)

        cdf = np.cumsum(self.kde_ys, axis=1) / np.sum(self.kde_ys, axis=1, keepdims=True)

        results = np.array([
            [np.interp(p, cdf[i], self.dmag_grid) for i in range(len(self.mag_grid))]
            for p in percentiles
        ])
        results = np.array([
            np.interp(mag_grid, self.mag_grid, results[i])
            for i in range(len(percentiles))
        ])

        return results[0] if scalar else results

    def sigma(self, mag: np.ndarray, dmag: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(sigma, capped) of each (mag, dmag): Phi^-1 of the dmag CDF at mag, bilinear on the grid; negative = ZTF
        brighter. Beyond what the grid resolves, +-SIGMA_CAP with capped True. NaN where undefined."""
        mag, dmag = np.asarray(mag, float), np.asarray(dmag, float)
        ys = np.nan_to_num(self.kde_ys, nan=0.0)
        tot = ys.sum(axis=1, keepdims=True)
        cdf = np.divide(np.cumsum(ys, axis=1), tot, out=np.full_like(ys, np.nan), where=tot > 0)
        mg, dg = self.mag_grid, self.dmag_grid
        fi = np.clip((mag - mg[0]) / (mg[1] - mg[0]), 0, len(mg) - 1 - 1e-9)
        fj = np.clip((dmag - dg[0]) / (dg[1] - dg[0]), 0, len(dg) - 1 - 1e-9)
        bad = ~np.isfinite(mag) | ~np.isfinite(dmag)
        fi, fj = np.nan_to_num(fi), np.nan_to_num(fj)
        i0, j0 = fi.astype(int), fj.astype(int)
        w, u = fi - i0, fj - j0
        c = ((1 - w) * ((1 - u) * cdf[i0, j0] + u * cdf[i0, j0 + 1]) +
             w * ((1 - u) * cdf[i0 + 1, j0] + u * cdf[i0 + 1, j0 + 1]))
        p_cap = norm.cdf(-SIGMA_CAP)
        low = (c < p_cap) | (dmag < dg[0])
        high = (c > 1 - p_cap) | (dmag > dg[-1])
        capped = (low | high) & ~bad & np.isfinite(c)
        z = norm.ppf(np.clip(c, p_cap, 1 - p_cap))
        # Off the Δmag grid the CDF above is the grid edge's, not the cap; report the cap.
        z[capped & low] = -SIGMA_CAP
        z[capped & high] = SIGMA_CAP
        z[bad | ~np.isfinite(c)] = np.nan
        return z, capped


def kde_envelopes(tabs: Dict[str, Table], mag_grid: np.ndarray = ENVELOPE_MAG_GRID,
                  dmag_grid: np.ndarray = np.linspace(-5, 5, 500), half_bin_width: float = ENVELOPE_HALF_WINDOW,
                  min_dmagerr: float = 0.01, n_sigma: float = 10.0, chunk: int = 200_000,
                  monotone_from: Optional[float] = ENVELOPE_MONOTONE_FROM, min_per_row: int = ENVELOPE_MIN_PER_ROW) -> Dict[str, Envelope_KDE]:
    """Rolling KDE envelopes per band: at each grid magnitude, the sources within +-`half_bin_width`, each a Gaussian in
    dmag of width its combined error (floored at `min_dmagerr`). A row with fewer than `min_per_row` objects takes the
    nearest measured row; fainter than `monotone_from`, rows are widened (`widen_faint_rows`)."""
    step = mag_grid[1] - mag_grid[0]
    per_window = int(round(2 * half_bin_width / step))                    # sub-bins per window (4 for 0.5 / 0.25)
    edge0 = mag_grid[0] - half_bin_width
    n_sub = len(mag_grid) + per_window - 1
    dg = dmag_grid[1] - dmag_grid[0]
    envelopes = {}
    for band, tab in tabs.items():
        zm, ze = np.asarray(tab[f'ZTF_{band}PSFMag'], float), np.asarray(tab[f'ZTF_{band}PSFMagErr'], float)
        pm, pe = np.asarray(tab[f'PSTARR_{band}PSFMag'], float), np.asarray(tab[f'PSTARR_{band}PSFMagErr'], float)
        mag, d = (zm + pm) / 2, zm - pm
        sig = np.maximum(np.sqrt(pe ** 2 + ze ** 2), min_dmagerr)
        ok = np.isfinite(mag) & np.isfinite(d) & np.isfinite(sig) & (sig < 100.0)
        sub = np.floor((mag - edge0) / step).astype(int)
        ok &= (sub >= 0) & (sub < n_sub)
        mag, d, sig, sub = mag[ok], d[ok], sig[ok], sub[ok]
        acc = np.zeros(n_sub * len(dmag_grid))
        for c0 in range(0, len(d), chunk):
            dd, ss, bb = d[c0:c0 + chunk], sig[c0:c0 + chunk], sub[c0:c0 + chunk]
            lo = np.clip(np.ceil((dd - n_sigma * ss - dmag_grid[0]) / dg).astype(int), 0, len(dmag_grid))
            hi = np.clip(np.floor((dd + n_sigma * ss - dmag_grid[0]) / dg).astype(int) + 1, 0, len(dmag_grid))
            n = np.maximum(hi - lo, 0)
            src_i = np.repeat(np.arange(len(dd)), n)
            gi = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + lo[src_i]
            z = (dmag_grid[gi] - dd[src_i]) / ss[src_i]
            w = np.exp(-0.5 * z * z) / ss[src_i]
            acc += np.bincount(bb[src_i] * len(dmag_grid) + gi, weights=w, minlength=acc.size)
        acc = acc.reshape(n_sub, len(dmag_grid))
        counts = np.bincount(sub, minlength=n_sub)
        kde_ys = np.array([acc[i:i + per_window].sum(axis=0) for i in range(len(mag_grid))])
        n_win = np.array([counts[i:i + per_window].sum() for i in range(len(mag_grid))])
        kde_ys[n_win < min_per_row] = np.nan
        if monotone_from is not None:
            kde_ys = widen_faint_rows(kde_ys, mag_grid, dmag_grid, monotone_from)
        envelopes[band] = Envelope_KDE(mag_grid, dmag_grid, kde_ys)
    return envelopes


def annotate_sigma(src: pd.DataFrame, envelopes: Dict[str, Dict[str, Envelope_KDE]]) -> pd.DataFrame:
    """Adds `{b}_dmag` and `{b}_sigma` (ZTF brighter = negative) against the envelope of each object's morphology. A
    limit bounds one direction: against the PS1 limit sigma is clipped at 0 from above, against the ZTF limit from
    below. A sub-threshold measurement standing in for a limit stays two-sided."""
    cols = {}
    morph = morphology(src)
    for b in BANDS:
        z, _, p, _ = compared_magnitudes(src, b)
        dmag = z - p
        sigma = np.full(len(src), np.nan)
        for m in MORPHOLOGIES:
            rows = morph == m
            sigma[rows] = envelopes[m][b].sigma(((z + p) / 2)[rows], dmag[rows])[0]
        cat = src[f'{b}_cat'].values
        against_ps1_limit = (cat == 1) & ~src[f'{b}_ps1_use_forced'].values
        against_ztf_limit = (cat == 2) & ~src[f'{b}_ztf_use_meas'].values
        sigma = np.where(against_ps1_limit, np.minimum(sigma, 0.0), np.where(against_ztf_limit, np.maximum(sigma, 0.0), sigma))   # NaN stays NaN
        sigma[cat < 0] = np.nan
        cols.update({f'{b}_dmag': dmag, f'{b}_sigma': sigma})
    return _attach(src, cols)
