# Downloading

Survey data the pipeline needs, fetched for one footprint.

| Run | What it does | Lands in |
|---|---|---|
| `python -m Downloading.footprint` | Rebuilds the footprint from IRSA's current listing | `Downloading/quadrants.csv` |
| `python -m Downloading.gaia` | Mirrors Gaia DR4 `gaia_source` (25 columns) | `<data>/gaia_dr4/` |
| `python -m Downloading.gaia_vari_agn` | Builds the Gaia DR4 variable-AGN table, keyed by `source_id` (enrichment joins it on the filter's `gaia_source_id`) | `<data>/catalogs/gaia_vari_agn_slim.parquet` |
| `python tools/fetch_ztf_products.py --products refimg refpsfcat` | Downloads the ZTF deep reference image and PSF catalogue of every footprint image | `<data>/ztf_data/field<6>/` |

Every download is resumable; add `--status` to see what is left and `--fields 860` to restrict it. On Cannon, submit
the matching script in `jobs/`.

Rebuilding the footprint needs `ztffields`; the downloads need nothing beyond the pipeline's own packages.

## Footprint

`quadrants.csv` lists every ZTF deep reference image we use: one row per field, CCD, quadrant and band. A field is in
if it is on ZTF's main grid, its centre has |b| ≥ 15° and Dec > −30° (PS1's limit), and IRSA has a deep reference
image of it.

Built 2026-12-02: 483 fields, 87,371 images (467 fields in g, r, i; 16 in g, r only).
