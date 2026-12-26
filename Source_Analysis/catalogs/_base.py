"""Shared crossmatch machinery for the local catalog modules.

`sdss_catalog`, `desi_catalog` and `tns_catalog` all do the same thing: hold a
slim parquet in memory, build a KD-tree over its coordinates once, and match
source positions against it. This holds that logic so the three stay
semantically identical -- they previously carried three copies of it, and
three copies of the same bugs.

Catalog frames are cached and handed back live rather than copied: DESI's is
~8.5 GB, so copying per call costs more than the mutation hazard. Treat frames
returned by `frame()` as read-only; mutating one corrupts every later query and
desynchronises row order from the cached KD-tree.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Column, MaskedColumn, Table


def _nullable(df: pd.DataFrame) -> pd.DataFrame:
    """Recast columns so unmatched rows can hold nulls without changing dtype.

    Plain int64 upcasts to float64 under `mask`, which silently corrupts values
    above 2**53 -- 98.9% of DESI TARGETIDs. Nullable Int64/boolean hold pd.NA
    directly. Applied unconditionally so the output schema is the same whether
    or not anything went unmatched.
    """
    out = {}
    for name, col in df.items():
        if isinstance(col.dtype, pd.CategoricalDtype):
            out[name] = col.astype(object)
        elif pd.api.types.is_integer_dtype(col.dtype):
            out[name] = col.astype('Int64')
        elif pd.api.types.is_bool_dtype(col.dtype):
            out[name] = col.astype('boolean')
        else:
            out[name] = col
    return pd.DataFrame(out, index=df.index)


def to_astropy_table(df: pd.DataFrame) -> Table:
    """Convert a crossmatch frame to an astropy Table with explicit dtypes.

    `Table.from_pandas` infers, and infers badly here. A pandas `string` column,
    or an object column holding pd.NA, becomes an astropy *object* column, which
    ECSV serialises as the repr of an empty masked array -- so a batch in which
    a catalog matched nothing writes garbage to the file. Integers matter too: a
    float64 detour silently rounds DESI TARGETIDs, 98.9% of which exceed 2**53.

    Empty strings are kept unmasked and distinct from nulls. ECSV cannot tell
    those apart on its own, so the writer must pass
    ``serialize_method={col: 'data_mask'}`` for the columns `text_column_names`
    reports.

    Float columns are written as plain NaN rather than masked. ECSV stores a
    masked value as an empty field, and on read astropy refills it with the
    dtype default -- 0.0 for a float -- so `np.asarray` on a masked magnitude
    column silently reports missing data as a real zero, and `np.isfinite`
    calls it finite. NaN has none of that ambiguity and reads back correctly
    without the caller needing `.filled()`. Integer and boolean columns have no
    NaN to fall back on, so they stay masked and do need `.filled()`.
    """
    cols = []
    for name in df.columns:
        s = df[name]
        na = s.isna().to_numpy()
        if pd.api.types.is_integer_dtype(s.dtype):
            cols.append(MaskedColumn(s.fillna(-1).to_numpy(dtype=np.int64), mask=na, name=name))
        elif pd.api.types.is_bool_dtype(s.dtype):
            cols.append(MaskedColumn(s.fillna(False).to_numpy(dtype=bool), mask=na, name=name))
        elif pd.api.types.is_float_dtype(s.dtype):
            cols.append(Column(s.to_numpy(dtype=float), name=name))
        else:
            lengths = s.dropna().astype(str).str.len()
            width = max(1, int(lengths.max())) if len(lengths) else 1
            vals = s.fillna('').astype(str).to_numpy(dtype=f'U{width}')
            cols.append(MaskedColumn(vals, mask=na, name=name))
    return Table(cols)


def text_column_names(table: Table) -> list[str]:
    """Columns needing ``serialize_method='data_mask'`` to survive an ECSV round
    trip with empty strings intact."""
    return [c for c in table.colnames if table[c].dtype.kind in ('U', 'S')]


def to_pandas_array(col) -> pd.Series:
    """Convert one astropy column to a nullable pandas array.

    The inverse of `to_astropy_table`, and subject to the same hazard from the
    other direction: `Table.to_pandas()` routes a *masked* integer column
    through float64 before producing nullable Int64, which silently rounds
    anything above 2**53 -- 98.9% of DESI TARGETIDs, by a few counts each. So
    the mask is applied by hand here rather than relying on `to_pandas`, and
    integers go straight from the int64 buffer to pandas `Int64`.

    This matters for anything reading the enriched tables back into pandas;
    `source_db/catalog_tier.py` does, and must use this rather than `Table.to_pandas()`.
    """
    mask = getattr(col, 'mask', None)
    mask = None if mask is None or np.ndim(mask) == 0 else np.asarray(mask, dtype=bool)
    values = np.ma.getdata(col.data) if mask is not None else np.asarray(col)
    if values.ndim != 1:
        raise ValueError(f'column {getattr(col.info, "name", "?")!r} is {values.ndim}-dimensional')

    kind = values.dtype.kind
    if kind == 'b':
        out = pd.Series(pd.array(values.astype(bool), dtype='boolean'))
    elif kind in 'iu':
        out = pd.Series(pd.array(values.astype('int64'), dtype='Int64'))
    elif kind in 'fc':
        # Plain float64/NaN, not nullable Float64: floats already arrive as NaN
        # from the enrichment step, and NaN compares and filters predictably.
        out = pd.Series(values.astype('float64'))
    else:
        # 'S' columns (e.g. filter_info) decode to str; everything else stringifies.
        out = pd.Series(pd.array(
            [None if v is None else (v.decode() if isinstance(v, bytes) else str(v))
             for v in values], dtype='string'))

    if mask is not None and mask.any():
        # `None` blanks correctly in every dtype above: NaN for float64, pd.NA
        # for the nullable extension dtypes.
        out[mask] = None
    return out


class LocalCatalog:
    """A slim parquet catalog with cached coordinates for cone searching.

    `row_filter` is applied when `filtered=True` (the default) to restrict the
    catalog to its preferred rows -- primary spectra, science targets and so on.
    """

    def __init__(
        self,
        parquet_path: Path,
        prefix: str,
        row_filter: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
    ) -> None:
        self.parquet_path = parquet_path
        self.prefix = prefix
        self.row_filter = row_filter
        self._frames: dict[bool, pd.DataFrame] = {}
        self._coords: dict[bool, SkyCoord] = {}

    def frame(self, filtered: bool = True) -> pd.DataFrame:
        """The catalog as a DataFrame. Cached; read-only by convention."""
        if filtered not in self._frames:
            df = pd.read_parquet(self.parquet_path)
            if filtered and self.row_filter is not None:
                df = df[self.row_filter(df)].reset_index(drop=True)
            self._frames[filtered] = df
        return self._frames[filtered]

    def coords(self, filtered: bool = True) -> SkyCoord:
        """Cached SkyCoord; building it also builds the KD-tree astropy reuses."""
        if filtered not in self._coords:
            df = self.frame(filtered)
            self._coords[filtered] = SkyCoord(df['ra'].values * u.deg, df['dec'].values * u.deg)
        return self._coords[filtered]

    def _payload_columns(self, df: pd.DataFrame, columns: Optional[list[str]]) -> list[str]:
        available = [c for c in df.columns if c not in ('ra', 'dec')]
        if columns is None:
            return available
        if isinstance(columns, str):
            raise TypeError("columns must be a list of names, not a single string")
        unknown = set(columns) - set(available)
        if unknown:
            raise KeyError(f'unknown column(s) for {self.prefix}: {sorted(unknown)}')
        return [c for c in available if c in columns]

    def match_nearest(
        self,
        ra: Sequence[float],
        dec: Sequence[float],
        radius_arcsec: float,
        filtered: bool = True,
        columns: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Nearest catalog row within `radius_arcsec` of each input position.

        One row per input, in input order. Inputs with no match -- or with
        non-finite coordinates -- come back with `<prefix>_matched` False and a
        null payload, so a missing value is never mistaken for a real one.
        """
        ra = np.atleast_1d(np.asarray(ra, dtype=float))
        dec = np.atleast_1d(np.asarray(dec, dtype=float))
        if ra.shape != dec.shape:
            raise ValueError(f'ra and dec must be the same length, got {ra.shape} and {dec.shape}')
        n = len(ra)
        idx = np.zeros(n, dtype=int)
        sep = np.full(n, np.nan)
        # astropy raises on NaN coordinates, which would lose the whole batch, so
        # non-finite inputs are held out and reported as unmatched.
        finite = np.isfinite(ra) & np.isfinite(dec)
        if finite.any():
            f_idx, f_sep, _ = SkyCoord(ra[finite] * u.deg, dec[finite] * u.deg).match_to_catalog_sky(
                self.coords(filtered)
            )
            idx[finite] = f_idx
            sep[finite] = f_sep.arcsec
        return self.matches(idx, sep, np.isfinite(sep) & (sep <= radius_arcsec), filtered, columns)

    def matches(self, idx: np.ndarray, sep: np.ndarray, matched: np.ndarray, filtered: bool = True,
                columns: Optional[list[str]] = None) -> pd.DataFrame:
        """`match_nearest`'s frame for a match chosen by the caller: catalog row `idx[i]` at `sep[i]` arcsec for
        input i, a null payload where `matched[i]` is False."""
        p = self.prefix
        cat = self.frame(filtered)
        keep = self._payload_columns(cat, columns)
        out = _nullable(cat.iloc[idx][keep].reset_index(drop=True))
        out = out.mask(pd.Series(~matched, index=out.index), axis=0)
        out.insert(0, f'{p}_matched', matched)
        out.insert(1, f'{p}_sep_arcsec', np.where(matched, sep, np.nan))
        # The matched catalog position, prefixed so it can't collide with the
        # caller's own ra/dec when this is joined onto a source table.
        out.insert(2, f'{p}_ra', np.where(matched, cat['ra'].values[idx], np.nan))
        out.insert(3, f'{p}_dec', np.where(matched, cat['dec'].values[idx], np.nan))
        return out

    def within_many(
        self,
        ra: Sequence[float],
        dec: Sequence[float],
        radius_arcsec: float,
        filtered: bool = True,
    ) -> pd.DataFrame:
        """Every catalog row within `radius_arcsec` of each input position.

        One row per (input, catalog row) pair, with the input's position in
        `input_index`, ordered by input then separation.
        """
        p = self.prefix
        i_in, i_cat, sep = self.pairs(ra, dec, radius_arcsec, filtered)
        out = self.frame(filtered).iloc[i_cat].reset_index(drop=True)
        out.insert(0, 'input_index', i_in)
        out.insert(1, f'{p}_sep_arcsec', sep)
        return out.sort_values(['input_index', f'{p}_sep_arcsec'], kind='stable').reset_index(drop=True)

    def pairs(self, ra: Sequence[float], dec: Sequence[float], radius_arcsec: float,
              filtered: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every (input, catalog row) pair within `radius_arcsec`: input index, catalog row, separation in arcsec.
        Non-finite inputs pair with nothing."""
        ra = np.atleast_1d(np.asarray(ra, dtype=float))
        dec = np.atleast_1d(np.asarray(dec, dtype=float))
        finite = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec))
        if not len(finite):
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)
        # Called on the inputs, search_around_sky returns the *argument's* index first.
        i_cat, i_in, sep2d, _ = SkyCoord(ra[finite] * u.deg, dec[finite] * u.deg).search_around_sky(
            self.coords(filtered), radius_arcsec * u.arcsec
        )
        return finite[i_in], i_cat, sep2d.arcsec

    def within(
        self,
        ra: float,
        dec: float,
        radius_arcsec: float,
        filtered: bool = True,
    ) -> pd.DataFrame:
        """Every catalog row within `radius_arcsec` of one position, nearest first."""
        p = self.prefix
        cat = self.frame(filtered)
        if not (np.isfinite(ra) and np.isfinite(dec)):
            return cat.iloc[:0].assign(**{f'{p}_sep_arcsec': []})

        i_cat, _, sep2d, _ = SkyCoord([ra] * u.deg, [dec] * u.deg).search_around_sky(
            self.coords(filtered), radius_arcsec * u.arcsec
        )
        out = cat.iloc[i_cat].copy()
        out[f'{p}_sep_arcsec'] = sep2d.arcsec
        return out.sort_values(f'{p}_sep_arcsec').reset_index(drop=True)
