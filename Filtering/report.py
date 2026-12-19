"""What a run did, as per-check count tables (`quality_table`, `sort_table`, `catalog_table`,
`significant_bands_table`) and flowcharts.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from Extracting.field_tables import BANDS
from Filtering.filters import (CATALOG, KEPT, NOT_COMPARABLE, SNR_MIN, branch_band_checks, comparison, Cuts,
    interesting_checks, population_checks, ps1_checks, real_checks, ztf_checks, ztf_forced)
from Filtering.forced import FORCED_BRIGHTER_STEP, forced_brighter

SURVEY_CHECKS = {'ztf': lambda src, b, cuts: ztf_checks(src, b, src.point_source.values, cuts),
                 'ps1': lambda src, b, cuts: ps1_checks(src, b, src.point_source.values, cuts)}
SURVEY_NAME = {'ztf': 'ZTF', 'ps1': 'PS1'}


def check_table(checks: List[Tuple[str, np.ndarray]], start: np.ndarray) -> pd.DataFrame:
    """Per check over the `start` rows, in order: `after` (passing it and every earlier check), `total fail` (failing
    it), `unique` (failing it and no other check), each with its % of the start."""
    n = max(int(start.sum()), 1)
    fails = [start & ~np.asarray(ok, bool) for _, ok in checks]
    n_fail = sum(f.astype(np.int8) for f in fails) if checks else None
    rows, alive = [], start.copy()
    for (label, ok), f in zip(checks, fails):
        alive &= ok
        tot, uniq = int(f.sum()), int((f & (n_fail == 1)).sum())
        rows.append({'check': label, 'after': int(alive.sum()), 'total fail': tot, 'total fail %': 100 * tot / n,
                     'unique': uniq, 'unique %': 100 * uniq / n})
    return pd.DataFrame(rows, columns=['check', 'after', 'total fail', 'total fail %', 'unique', 'unique %']).set_index('check')


def quality_table(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """`check_table` of one survey's quality checks (`ztf_checks` or `ps1_checks`) per band over every object, each band
    on its own; indexed by (band, check)."""
    start = np.ones(len(src), bool)
    return pd.concat({b: check_table(SURVEY_CHECKS[survey](src, b, cuts), start) for b in BANDS}, names=['band', 'check'])


def catalog_checks(src: pd.DataFrame, catalog: int, cuts: Cuts = Cuts()) -> List[Tuple[str, np.ndarray]]:
    """A catalog's chain after the sort as object-wide (label, passes) checks, in pipeline order: `real_checks`, each of
    `branch_band_checks` as '>= 2 compared bands still pass', `population_checks`, FORCED_BRIGHTER_STEP (once forced
    fits exist) and `interesting_checks`. Passing all of them is being a candidate."""
    checks = real_checks(src, catalog, cuts)
    m = {b: src[f'{b}_cat'].values >= 0 for b in BANDS}
    for label, ok in branch_band_checks(src, catalog, cuts):
        m = {b: m[b] & ok[b] for b in BANDS}
        checks.append((label, sum(m[b].astype(int) for b in BANDS) >= 2))
    checks += population_checks(src)
    if not all(f'{b}_sigma' in src for b in BANDS):
        return checks
    if any(ztf_forced(src, b).any() for b in BANDS):
        checks.append((FORCED_BRIGHTER_STEP, ~forced_brighter(src)))
    return checks + interesting_checks(src, m)


def catalog_table(src: pd.DataFrame, cuts: Cuts = Cuts()) -> pd.DataFrame:
    """`check_table` of `catalog_checks` per catalog over the objects sorted into it; indexed by (catalog, check). The
    optional `snr_keep` step is not included."""
    return pd.concat({name: check_table(catalog_checks(src, k, cuts), src.catalog.values == k) for k, name in CATALOG.items()},
                     names=['catalog', 'check'])


def sort_table(src: pd.DataFrame) -> pd.DataFrame:
    """Objects by the bands with a comparison of any kind (`comparison` of the band's statuses, before an in_both object
    drops its one-sided bands) against the catalog they are sorted into."""
    combo = np.full(len(src), '', dtype=object)
    for b in BANDS:
        c = comparison(src[f'{b}_ztf_status'].values.astype(str), src[f'{b}_ps1_status'].values.astype(str))
        combo = combo + np.where(c >= 0, b, '')
    combo = np.where(combo == '', 'none', combo)
    cat = pd.Series(src.catalog.values).map({**CATALOG, -1: NOT_COMPARABLE})
    t = pd.crosstab(pd.Series(combo, name='compared bands'), cat.rename('catalog'))
    order = ['gri', 'gr', 'gi', 'ri', 'g', 'r', 'i', 'none']
    t = t.reindex(index=[o for o in order if o in t.index], columns=[*CATALOG.values(), NOT_COMPARABLE], fill_value=0)
    t['total'] = t.sum(axis=1)
    return pd.concat([t, t.sum().rename('total').to_frame().T])


def significant_bands_table(candidates: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Candidates by the bands that made them one (compared, not dropped by a check, |sigma| > SIGMA_BOUNDARY: the
    bands `{b}_dropped_by` records as kept), per catalog."""
    cols = {}
    for name, cand in candidates.items():
        combo = np.full(len(cand), '', dtype=object)
        for b in BANDS:
            big = cand[f'{b}_dropped_by'].astype(str).values == KEPT
            combo = combo + np.where(big, b, '')
        cols[name] = pd.Series(combo, dtype=object).value_counts()
    t = pd.DataFrame(cols).fillna(0).astype(int)
    first = [o for o in ('gri', 'gr', 'gi', 'ri') if o in t.index]
    return t.reindex(first + [o for o in t.index if o not in first])


def _fraction(v: float) -> str:
    return f'{v:.3f}' if v >= 0.001 or v == 0 else f'{v:.1e}'


def _rows_text(rows: List[Tuple[str, Optional[int], Optional[float]]]) -> str:
    """Box text: a header, then one line per (name, pass, fraction of the start); None prints a dash."""
    w = max(len(r[0]) for r in rows)
    head = f"{'':<{w}}  {'Pass':>11}  {'Fraction':>8}"
    lines = [f"{name:<{w}}  {('—' if n is None else f'{n:,}'):>11}  {('—' if f is None else _fraction(f)):>8}" for name, n, f in rows]
    return '\n'.join([head] + lines)


def _box_width_for_text(text: str, fontsize: float = 12.5, inches_per_unit: float = 0.5, padding: float = 0.5) -> float:
    """The minimum schemdraw Box width that holds `text`: TextPath's glyph extent with an empirical 1.13x correction
    (it underestimates matplotlib's rendered width)."""
    fp = FontProperties(size=fontsize)
    max_w_pts = 0.0
    for line in text.split('\n'):
        if line.strip():
            tp = TextPath((0, 0), line, prop=fp)
            bb = tp.get_extents()
            max_w_pts = max(max_w_pts, bb.width)
    text_units = (max_w_pts / 72.0) / inches_per_unit * 1.13
    return max(3.0, text_units + padding)


def _flowchart(start: str, steps: List[Tuple[str, str]], end: Optional[Tuple[str, str]] = None):
    """A vertical chain of boxes: `start`, then each (arrow label, box text), then the optional `end` the same way;
    monospace box text so the columns line up."""
    import schemdraw
    from schemdraw import flow
    from schemdraw.elements import Line
    font, fontsize = 'monospace', 14                           # schemdraw's default size; a monospace glyph is ~0.6 em
    size = lambda t, pad: (max(len(l) for l in t.split('\n')) * 0.6 * fontsize / 72 / 0.5 + 2 * pad, 0.45 * (t.count('\n') + 1) + 0.4)
    chain = steps + ([end] if end else [])
    label_w = max((_box_width_for_text(l, padding=0.0) for l, _ in chain), default=0.0)
    with schemdraw.Drawing(show=False) as d:
        w, h = size(start, 1.5)
        prev = d.add(flow.Start(w=w, h=h).label(start, font=font))
        for label, text in chain:
            d += flow.Arrow().down(d.unit / 2).at(prev.S).label(label)
            w, h = size(text, 1.0)
            prev = d.add(flow.Box(w=w, h=h).anchor('N').label(text, font=font))
        d += Line().at((-label_w - 4.0, 0)).to((-label_w - 3.99, 0)).color('none')   # room for the arrow labels
    return d


def quality_flowchart(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts(), table: Optional[pd.DataFrame] = None):
    """One survey's quality checks as a flowchart: every object, then each check with g, r, i on their own (Pass:
    passing it and every earlier check; Fraction: of every object), then the usable sides (Total) split into Detected
    (D, S/N >= SNR_MIN) and Undetected (L or U)."""
    table = quality_table(src, survey, cuts) if table is None else table
    n = len(src)
    checks = list(table.loc[BANDS[0]].index)
    steps = [(c, _rows_text([(b, int(table.loc[(b, c), 'after']), table.loc[(b, c), 'after'] / n) for b in BANDS])) for c in checks]
    w = 10
    det = [f"{'':<2}  " + '  '.join(f'{h:>{w}}' for h in ('Total', 'Detected', 'Undetected'))]
    for b in BANDS:
        st = pd.Series(src[f'{b}_{survey}_status'].values.astype(str)).value_counts()
        counts = (n - st.get('X', 0), st.get('D', 0), st.get('L', 0) + st.get('U', 0))
        det.append(f'{b:<2}  ' + '  '.join(f'{int(c):>{w},}' for c in counts))
    return _flowchart(f'{SURVEY_NAME[survey]} quality\nobjects {n:,}', steps, (f'SNR >= {SNR_MIN:g}', '\n'.join(det)))


def catalog_flowchart(src: pd.DataFrame, cuts: Cuts = Cuts(), table: Optional[pd.DataFrame] = None):
    """The catalogs' object-wide checks after the sort as one flowchart: the objects sorted into each catalog, then
    each check with in_both, in_ztf, in_pstarr (Pass: passing it and every earlier check; Fraction: of the
    objects sorted into the catalog; a dash where the catalog has no such check)."""
    table = catalog_table(src, cuts) if table is None else table
    names = list(CATALOG.values())
    start = {name: int((src.catalog.values == k).sum()) for k, name in CATALOG.items()}
    order: List[str] = []                                   # every catalog's checks, in chain order
    for name in names:
        own = list(table.loc[name].index)
        for i, c in enumerate(own):
            if c not in order:
                prev = [x for x in own[:i] if x in order]
                order.insert(order.index(prev[-1]) + 1 if prev else 0, c)
    def row(name, c):
        if c not in table.loc[name].index:
            return (name, None, None)
        after = int(table.loc[(name, c), 'after'])
        return (name, after, after / max(start[name], 1))
    steps = [(c, _rows_text([row(name, c) for name in names])) for c in order]
    return _flowchart('sorted into catalogs\n' + _rows_text([(name, start[name], 1.0) for name in names]), steps)
