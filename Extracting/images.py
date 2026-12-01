"""Load a ZTF deep reference image into an `Image`: linear counts (DN) with NaN marking unusable pixels, the header
calibration (zero point, FWHM, limiting magnitude), and the effective gain for a Poisson noise term. IRSA's per-pixel
uncertainty map (`refunc`) is not used: on field 345 it masked no pixel beyond the image's own NaNs and changed
aperture errors by ~1%, so it was not worth the 3.4 TB download.

Units: pixel values C are DN, with m = MAGZP - 2.5 log10(C). One frame of gain g (e/ADU) holds N_e = g C electrons,
Poisson, so Var(C) = Var(N_e) / g^2 = C / g.

Co-add gain (ZSDS Explanatory Supplement section 6.7): the N frames are rescaled to MAGZP by f_i = 10^(0.4 (MAGZP - ZP_i))
and (trimmed-)averaged, C = (1/N) sum_i f_i C_i, so
    Var(C) = (1/N^2) sum_i f_i^2 C_i / g = C <f> / (N g),   i.e.   g_eff = N g / <f>.
The header gives only the median scale MEDSCL, used for <f>; trimming and coverage below N are ignored."""
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

ZTF_GAIN_PER_FRAME = 6.2  # e/ADU, Dekany et al. 2020 (PASP 132, 038001), Table 3; also the pipeline's egain


@dataclass(frozen=True)
class Image:
    """A calibrated image in linear counts with its calibration; NaN marks unusable pixels."""
    band: str
    name: str
    data: np.ndarray                   # float32, NaN where bad
    wcs: WCS
    zero_point: float                  # AB mag of one count
    fwhm_px: float
    pixel_scale: float                 # arcsec per pixel
    gain: float                        # effective e/ADU for a Poisson term: Var(C) = C / gain
    mag_limit: Optional[float]         # the header's limiting magnitude, if any
    header: fits.Header

    @property
    def bad(self) -> np.ndarray:
        return np.isnan(self.data)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape


def load_refimg(path: str, band: Optional[str] = None) -> Image:
    """A ZTF deep reference image; the coadd's own NaNs mark the unimaged edges. gain = 6.2 NFRAMES / MEDSCL (module docstring)."""
    with fits.open(path) as hdul:
        header = hdul[0].header.copy()
        data = np.array(hdul[0].data, dtype=np.float32)
    if 'RADECSYS' in header:
        if 'RADESYS' not in header:
            header['RADESYS'] = header['RADECSYS']
        del header['RADECSYS']
    wcs = WCS(header)
    if band is None:
        band = os.path.basename(path).split('_z')[1][0]
    fwhm = float(header['MEDFWHM']) if 'MEDFWHM' in header else float(header['SEEING'])
    return Image(
        band=band, name=os.path.basename(path).replace('_refimg.fits', ''),
        data=data, wcs=wcs, zero_point=float(header['MAGZP']), fwhm_px=fwhm,
        pixel_scale=float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0),
        gain=ZTF_GAIN_PER_FRAME * float(header['NFRAMES']) / float(header['MEDSCL']),
        mag_limit=float(header['MAGLIM']) if 'MAGLIM' in header else None, header=header,
    )
