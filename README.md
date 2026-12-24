# long_transients

Long-duration transients: ZTF deep reference images against the PS1 DR2 stack catalog, one ZTF field at a time.

## Structure

| | |
|---|---|
| `Downloading/` | the footprint and the bulk mirrors (Gaia DR4, CasJobs) |
| `Extracting/` | **build**: a field's tables, ePSFs and blend grids (`field_tables.py` is the driver) |
| `Filtering/` | **filter**: a field's tables into candidates (`filter_field.py` is the driver) |
| `jobs/` | one Slurm script per entry point (`jobs/README.md`) |
| `tools/`, `experiments/` | fetchers and catalog builders; one-off studies |
| `Source_Analysis/`, `ztf_fp_query/` | per-source analysis: catalogs, light curves, forced photometry |
| `source_db/`, `api/`, `web/`, `deploy/`, `lt` | the vetting website: database build, API, frontend (`./lt`) |
| `docs/`, `Notebooks/`, `tests/` | `docs/object_columns.md` lists every column |

## Running a field

```
python tools/fetch_ztf_products.py ...             # ZTF reference images + PSF catalogs  (jobs/fetch_ztf_products.sh)
python -m Extracting.field_tables FIELD            # build                                (jobs/build_field_tables.sh)
python -m Filtering.filter_field run FIELD         # filter                               (jobs/filter_field.sh)
python -m Filtering.filter_field explain FIELD RA DEC
```

Both write under `<data>/fields/<field>/` (`<data>`: `Data/` locally, `$LT_DATA` on Cannon):

```
000669
├── ztf_g.parquet                    # build: each band's DAOPhot detections, quadrants merged
├── ztf_r.parquet
├── ztf_i.parquet
├── ztf.parquet                      # the bands merged into ZTF objects
├── ps1.parquet                      # the PS1 stack catalog over the field, one row per object
├── merged.parquet                   # every ZTF object with its PS1 match, then every unmatched PS1 object
├── quadrants                        # one of each per reference image (CCD, quadrant, band)
│   ├── ztf_c01_q1_g.parquet         # DAOPhot catalog
│   ├── mask_c01_q1_g.npz            # mask, depth and coverage
│   ├── cull_c01_q1_g.parquet        # peak culling
│   ├── kron_c01_q1_g.parquet        # Kron photometry
│   ├── epsf_c01_q1_g.npz            # empirical PSF
│   ├── blend_c01_q1_g.npz           # blend grid
│   └── ...
└── filter                           # filter
    ├── objects.parquet              # every object, with what happened to it
    ├── in_both_candidates.parquet
    ├── in_ztf_candidates.parquet
    ├── in_pstarr_candidates.parquet
    ├── quality_ztf.csv              # per-check counts
    ├── quality_ps1.csv
    ├── sort.csv
    ├── steps.csv                    # objects and bands left after every step
    ├── envelope_point_g.npz         # Δmag envelopes, per morphology and band
    ├── envelope_extended_g.npz
    └── ...
```

## The filtering pipeline at a glance

```mermaid
flowchart TD
    IN["<b>Input</b><br/>one row per object: ZTF detections in g, r, i (DAOPhot + our Kron photometry, deblended as psphot does: a ZTF-only peak inside a brighter object's light is culled and compared in no band)<br/>+ the matched PS1 stack object, or a PS1-only object"]
    Q["<b>1 · Quality</b> — per band, per survey<br/>is the data here usable?<br/>(a PS1 detection: its PS1 entry not BAD_STACK / SUSPECT_STACK)<br/><i>usable, or X</i>"]
    D["<b>2 · Detection</b> — per band, per usable side<br/>what does the survey have?<br/><i>D measured at S/N ≥ 5 · L measured below · U nothing: its limit stands in</i>"]
    S["<b>3 · Comparison and sorting</b><br/>per band: (D, D) two-sided · (D, L/U) ZTF vs PS1 limit · (L/U, D) PS1 vs ZTF limit · an X or (L/U, L/U): nothing<br/>per object: ≥ 2 two-sided bands, or one two-sided band + bands where the other side is a sub-threshold measurement → <b>in_both</b> · ≥ 2 one-sided bands of one kind → <b>in_ztf</b> / <b>in_pstarr</b> · else not comparable (with the reason)"]
    CONF["<b>4 · Confident</b> — is it one real object?<br/>in_pstarr: PS1 nStackDetections ≥ 2, ≥ 4 without a ZTF match (over the entries its detected bands come from)<br/>in_ztf extended: ZTF basin ≤ 150 px<br/>per band, in_ztf point sources: chi ≤ 2.5<br/>per band: no measurement brighter than 15 mag (the envelopes' bright edge)"]
    POP["<b>5 · Population</b> — not Galactic<br/>no Gaia proper motion or parallax at 5σ"]
    CAL["<b>6 · Calibrate</b> on what is left<br/>each survey's 75 % point-source recovery limit per band (ZTF from the reference image's depth and noise ratio, PS1 from its injection-recovery test of the stack) · the Δmag envelope from the two-sided bands that pass step 4 (before the Gaia checks, which remove the bright point sources), one per morphology (PSF Δmag for point sources, Kron Δmag for extended objects)"]
    INT["<b>7 · Interesting</b><br/>σ from the envelope: either sign for in_both, ZTF brighter only for in_ztf, PS1 brighter only for in_pstarr<br/>|σ| > 3 in ≥ 2 bands, ≥ 2 of them the same sign"]
    OUT["<b>candidates</b>: in_both · in_ztf · in_pstarr"]
    IN --> Q --> D --> S --> CONF --> POP --> CAL --> INT --> OUT
```

Every band of every object ends step 3 with one of these on each survey's side:

| status | meaning |
|---|---|
| X | a quality check failed: this survey's side of the band is unusable, so the band compares nothing |
| D | measured at S/N ≥ 5 |
| L | measured below S/N 5: used if brighter than the survey's limit, else the limit stands in |
| U | nothing measured: the survey's completeness limit stands in |

The quality checks (step 1), each answering "is the data at this position sound?" and nothing about the object:

| ZTF side | PS1 side |
|---|---|
| the object is its own peak: matched to PS1, or kept by the culling in ≥ 2 bands (its only band, if one) | |
| outside every Gaia G < 13.5 star's mask: its circle and eight spike strips | not one of MAST's mis-registered polar skycells (with or without a PS1 object) |
| the reference image covers the position | |
| | the DR2 catalog covers the position: not in one of MAST's missing-data boxes (grown by 10″), Dec > −30 (without a PS1 object) |
| | PS1 measured some object in the band within 1′ (without a PS1 object: its stack reaches the position) |
| | the band's deep stack recovers 75 % of injected sources at some magnitude (without a PS1 detection in the band; no stack, or one that never reaches 90 %: partly exposed on the survey edge or crowded in the Galactic plane) |
| DAOPhot flags = 0 | stack nFrames ≥ 4 |
| point sources: DAOPhot chi ≤ 6 (the PSF fit did not fail) | |
| point sources, detections at S/N ≥ 5: \|sharp\| ≤ 0.5 (neither broader nor narrower than the PSF) | |
| > 5 px from a masked pixel (at the detection, or at the PS1 position for a limit) | residual sky ≤ 1e-7 |
| extended objects: Kron aperture ≤ 10 % masked | not DEFECT, PEAK_ON_SPIKE, ON_SPIKE, ON_STARCORE, ON_BURNTOOL, SATSTAR, SATSTAR_PROFILE |
| extended objects: a Kron magnitude where the PSF S/N ≥ 5 (the photometry they are judged by; fainter without one: sub-threshold, the limit stands in) | extended objects: likewise |
| | measured in the band (a PS1 object with no row for the band tells us nothing) |
| | psfQfPerfect > 0.85 |
| | point sources: psfChiSq ≤ 36 (PSF-fit reduced χ²; the ZTF chi ≤ 6 cut squared) |
| | a stack row from the primary skycell of the band's PS1 entry (infoFlag3 STACK_PRIMARY; not seen only in a neighbour's overlap) |
| | a PS1 detection measured on the primary stack (the band's own infoFlag3 STACK_PRIMARY; not only on another stack image of the same sky) |

Code: `Filtering/` (`filter_field.py`, `filters.py`, `tally.py`, `envelope.py`, `forced.py`, `report.py`) (`quality_filters`, `detection_status`, `COMPARISON`, `object_catalog`, `real_checks`, `annotate_limits`, `kde_envelopes`,
`filter_prepared`); every object's record of what happened to it is in `objects.parquet` (`{b}_dropped_by`, `outcome`; `python -m Filtering.filter_field explain FIELD RA DEC`).
Every column of the field tables and the object table, native or ours: `docs/object_columns.md`.
Walkthrough with field 860: `Notebooks/pipeline_review_860.ipynb`.
