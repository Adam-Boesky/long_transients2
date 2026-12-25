"""epsf: the stars each image's ePSF is built from."""
import numpy as np
import pandas as pd

from Extracting import epsf as epsf_mod


def test_the_epsf_stars_are_clean_isolated_ps1_point_sources_whatever_the_filter_cuts():
    good = {'ztf_idx': 0, 'ps1_idx': 0, **{f'{b}_{c}': v for b in 'gri' for c, v in (('ztf_snr', 60.0), ('ztf_psf', 18.0), ('ztf_chi', 1.0),
                                                                                    ('ztf_sharp', 0.0), ('ztf_nan_dist', 40.0), ('ps1_psf', 18.0), ('ps1_kron', 18.0))},
            'bright_star_d_over_R': np.inf, 'in_star_spike': False, 'ps1_nStackDetections': 10}
    bad = [{'ps1_idx': -1}, {'g_ztf_snr': 10.0}, {'g_ztf_psf': 14.0}, {'g_ztf_chi': 2.0}, {'g_ztf_sharp': 0.5},
           {'g_ztf_nan_dist': 5.0}, {'g_ps1_kron': 17.5}, {'g_ps1_kron': np.nan},
           {'bright_star_d_over_R': 0.9}, {'bright_star_d_over_R': 2.0, 'in_star_spike': True}]          # in a bright star's circle, its spike
    rows = pd.DataFrame([good] + [{**good, **b} for b in bad])
    rows['dec'] = rows['ps1_dec'] = np.arange(len(rows)) * 1.0; rows['ra'] = rows['ps1_ra'] = 10.0
    rows.loc[1, 'ps1_ra'] = 10.0 + 1 / 3600                                       # the row's own PS1 position is no neighbour
    stars = epsf_mod.psf_stars(rows)
    assert list(stars['g']) == [True] + [False] * len(bad)
    assert list(stars['r']) == [True, False] + [True] * 7 + [False] * 2     # a band-level failure in g leaves r a star; a mask fails every band
    near = lambda arcsec, nstack, ps1=True: {'ztf_idx': 0, 'ps1_idx': 0 if ps1 else -1, 'ra': 10.0, 'dec': arcsec / 3600,
                                             'ps1_ra': 10.0, 'ps1_dec': arcsec / 3600, 'ps1_nStackDetections': nstack,
                                             'bright_star_d_over_R': np.inf, 'in_star_spike': False}
    for neighbour, star in ((near(12.0, 4), False), (near(12.0, 3), True), (near(16.0, 10), True),   # PS1 objects in > 3 stacks within 15"
                            (near(8.0, np.nan, ps1=False), True)):                                     # a ZTF-only neighbour does not count
        assert epsf_mod.psf_stars(pd.concat([rows.iloc[:1], pd.DataFrame([neighbour])], ignore_index=True))['r'][0] == star, neighbour
    faint = lambda arcsec, mag: {**near(arcsec, 10), 'r_ps1_psf': mag}        # the faint-neighbour stars: r band, the star at 18.0
    for neighbour, star in ((faint(12.0, 21.5), True), (faint(12.0, 20.5), False), (faint(5.0, 21.5), False),   # 3 mag fainter beyond 6" is ignored
                            (faint(12.0, np.nan), False)):                                                         # no magnitude: counts
        both = pd.concat([rows.iloc[:1], pd.DataFrame([neighbour])], ignore_index=True)
        assert epsf_mod.psf_stars(both, faint_neighbours=True)['r'][0] == star and not epsf_mod.psf_stars(both)['r'][0], neighbour
