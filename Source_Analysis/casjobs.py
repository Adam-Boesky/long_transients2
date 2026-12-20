"""Per-object Pan-STARRS light-curve queries through MAST CasJobs (the client: `Downloading.casjobs`). The site's
bulk backfill is `source_db.lightcurves.panstarrs`.
"""
import numpy as np
from astropy.table import Table

from Downloading.casjobs import MASTCASJOBS
from Extracting.ps1_stack import flag_set
from Extracting.utils import img_flux_to_ab_mag


def _add_pstarr_mag_cols(tab: Table) -> Table:
    mags, magerrs = img_flux_to_ab_mag(tab['psfFlux'], fluxerr=tab['psfFluxErr'], zero_point=8.9)  # 8.9 is used by 
    tab['mag'] = mags
    tab['magerr'] = magerrs

    return tab


def _drop_bad_pstarr_flags(tab: Table) -> Table:
    """Drop bad flags. For flag references see https://outerspace.stsci.edu/display/PANSTARRS/PS1+Detection+Flags."""
    tab = tab[~flag_set(np.asarray(tab['infoFlag']), 2048)]   # source is thought to be a defect
    tab = tab[~flag_set(np.asarray(tab['infoFlag2']), 4)]     # weird forced photometry thing

    return tab


def get_pstarr_lc_from_id(objid) -> Table:
    """Detections of one PS1 object, or of several (an iterable of ids): a source PS1 lists as several objects."""
    objids = ', '.join(str(int(i)) for i in np.atleast_1d(objid))

    # Construct the query
    query = f"""
SELECT d.objID, d.ra, d.dec, d.obsTime, d.filterID, d.psfFlux, d.psfFluxErr, d.infoFlag, d.infoFlag2, d.zp FROM Detection d WHERE d.objID IN ({objids})
"""

    # Get table and add mag cols
    tab = MASTCASJOBS.quick(query, task_name=f"PanSTARRS_lc")
    tab = _drop_bad_pstarr_flags(tab)
    tab = _add_pstarr_mag_cols(tab)

    return tab


def get_pstarr_lc_from_coord(ra: float, dec: float, rad_arcsec: float = 1.0) -> Table:
    # fGetNearestObjEq takes ARCMINUTES, so convert. This used to pass
    # rad_arcsec straight through, making the radius 60x too large.
    # Nearest, not nearby: PS1 duplicates sources at skycell boundaries.
    query = f"""
SELECT d.objID, d.ra, d.dec, d.obsTime, d.filterID, d.psfFlux, d.psfFluxErr, d.infoFlag, d.infoFlag2, d.zp
FROM fGetNearestObjEq({ra}, {dec}, {rad_arcsec / 60.0}) nb
INNER JOIN Detection d on d.objID = nb.objID
"""

    # Get table and add mag cols
    tab = MASTCASJOBS.quick(query, task_name=f"PanSTARRS_lc")
    tab = _drop_bad_pstarr_flags(tab)
    tab = _add_pstarr_mag_cols(tab)

    return tab
