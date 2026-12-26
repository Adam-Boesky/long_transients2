"""What a run did, as count tables (`quality_table`, `sort_table`, `significant_bands_table`) and flowcharts; the
counts after every step of the filter are `Filtering.tally.Tally.table`.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from Extracting.ps1_stack import BANDS
from Filtering.filters import CATALOG, NOT_COMPARABLE, SNR_MIN, comparison, Cuts, ps1_checks, ztf_checks
from Filtering.tally import KEPT

SURVEY_CHECKS = {'ztf': lambda src, b, cuts: ztf_checks(src, b, src.point_source.values, cuts),
                 'ps1': lambda src, b, cuts: ps1_checks(src, b, src.point_source.values, cuts)}
SURVEY_NAME = {'ztf': 'ZTF', 'ps1': 'PS1'}
FORCED_STAGE, COMBINED_STAGE = 'forced ZTF', 'combined'   # a step table's stages after the first: `filter_field.rejudge_forced`, `combine_fields.merge_steps`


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


def _flowcharts(chains: List[Tuple[str, List[Tuple[str, str]], Optional[Tuple[str, str]]]], gap: float = 1.0):
    """Vertical chains of boxes side by side, tops level. Each chain is (start, steps, end): the `start` text, then each
    (arrow label, box text), then the optional `end` the same way. Monospace box text so the columns line up."""
    import schemdraw
    from schemdraw import flow
    from schemdraw.elements import Line
    font, fontsize = 'monospace', 14                           # schemdraw's default size; a monospace glyph is ~0.6 em
    size = lambda t, pad: (max(len(l) for l in t.split('\n')) * 0.6 * fontsize / 72 / 0.5 + 2 * pad, 0.45 * (t.count('\n') + 1) + 0.4)
    with schemdraw.Drawing(show=False) as d:
        x = right_edge = 0.0
        for k, (start, steps, end) in enumerate(chains):
            chain = steps + ([end] if end else [])
            half_box = max([size(start, 1.5)[0]] + [size(text, 1.0)[0] for _, text in chain]) / 2
            left = max(max((_box_width_for_text(label, padding=0.0) for label, _ in chain), default=0.0) + 0.5, half_box)   # the arrow labels sit left of the chain
            x = right_edge + gap + left if k else 0.0
            if k == 0:
                d += Line().at((-left - 0.5, 0)).to((-left - 0.49, 0)).color('white')   # room for the first chain's arrow labels ('none' is refused by schemdraw 0.21)
            w, h = size(start, 1.5)
            prev = d.add(flow.Start(w=w, h=h).anchor('N').at((x, 0)).label(start, font=font))
            for label, text in chain:
                d += flow.Arrow().down(d.unit / 2).at(prev.S).label(label)
                w, h = size(text, 1.0)
                prev = d.add(flow.Box(w=w, h=h).anchor('N').label(text, font=font))
            right_edge = x + half_box
    return d


def _flowchart(start: str, steps: List[Tuple[str, str]], end: Optional[Tuple[str, str]] = None):
    """One chain of `_flowcharts`."""
    return _flowcharts([(start, steps, end)])


def status_table(src: pd.DataFrame, survey: str) -> pd.DataFrame:
    """Per band, the objects whose `survey` side is usable (total), split into detected (D, S/N >= SNR_MIN) and
    undetected (L or U)."""
    rows = {}
    for b in BANDS:
        st = src[f'{b}_{survey}_status'].value_counts()
        rows[b] = (len(src) - st.get('X', 0), st.get('D', 0), st.get('L', 0) + st.get('U', 0))
    return pd.DataFrame.from_dict(rows, orient='index', columns=['total', 'detected', 'undetected']).rename_axis('band')


def quality_flowchart(src: pd.DataFrame, survey: str, cuts: Cuts = Cuts(), table: Optional[pd.DataFrame] = None):
    """`draw_quality_flowchart` of one survey's checks over `src`."""
    table = quality_table(src, survey, cuts) if table is None else table
    return draw_quality_flowchart(survey, table, status_table(src, survey), len(src))


def draw_quality_flowchart(survey: str, table: pd.DataFrame, status: pd.DataFrame, n: int):
    """One survey's quality checks as a flowchart, from its `quality_table` and `status_table` over `n` objects: every
    object, then each check with g, r, i on their own (Pass: passing it and every earlier check; Fraction: of every
    object), then the usable sides (Total) split into Detected and Undetected."""
    checks = list(table.loc[BANDS[0]].index)
    steps = [(c, _rows_text([(b, int(table.loc[(b, c), 'after']), table.loc[(b, c), 'after'] / n) for b in BANDS])) for c in checks]
    w = 10
    det = [f"{'':<2}  " + '  '.join(f'{h:>{w}}' for h in ('Total', 'Detected', 'Undetected'))]
    for b in BANDS:
        det.append(f'{b:<2}  ' + '  '.join(f'{int(c):>{w},}' for c in status.loc[b, ['total', 'detected', 'undetected']]))
    return _flowchart(f'{SURVEY_NAME[survey]} quality\nobjects {n:,}', steps, (f'SNR >= {SNR_MIN:g}', '\n'.join(det)))


def catalog_flowchart(steps: pd.DataFrame):
    """The catalogs' steps after the sort, one chain per catalog side by side, from a step table (`Tally.table`, or
    `steps.csv` summed over fields): the objects sorted into the catalog, then each of its own steps (Pass: the objects
    left after it; Fraction: of the objects sorted in). With a forced ZTF stage in the table, the in_pstarr chain goes
    on to where that pass left its candidates; with a combined stage (`combine_fields`), every chain ends with its
    candidates over all fields and the distinct objects among them."""
    stage = lambda name: steps[steps.stage == name] if 'stage' in steps else steps.iloc[:0]
    first = stage(steps.stage.iloc[0]) if 'stage' in steps else steps
    forced, combined = stage(FORCED_STAGE), stage(COMBINED_STAGE)
    counts = lambda rows: '\n'.join(f'{label:<16}  {int(n):>9,}' for label, n in rows)
    chains = []
    for name in CATALOG.values():
        left = first[first.catalog == name].set_index('step').objects                # step -> objects left, in chain order
        n_sorted = int(left.iloc[0])                                                 # the 'sorted into' row
        boxes = [(step, _rows_text([('', int(n), n / max(n_sorted, 1))])) for step, n in left.iloc[1:].items()]
        if name == 'in_pstarr' and len(forced):
            after = {c: int(forced[forced.catalog == c].objects.iloc[-1]) for c in CATALOG.values()}   # candidates of each catalog after the pass
            boxes.append(('forced ZTF photometry, then every filter again', counts(
                [('still in_pstarr', after['in_pstarr']), ('now in_both', after['in_both']), ('now in_ztf', after['in_ztf']),
                 ('dropped', int(left.iloc[-1]) - sum(after.values()))])))
        if len(combined):
            rows, objects = combined[combined.catalog == name].objects
            boxes.append(('overlapping fields merged', counts([('candidate rows', rows), ('distinct objects', objects)])))
        chains.append((f'sorted into {name}\n{n_sorted:,}', boxes, None))
    return _flowcharts(chains)
