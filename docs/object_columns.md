# Table columns

`{b}` is g, r or i. **N** marks a survey-native value (source in brackets); everything else is ours. A table holds its
own data plus row indices of its parents, never anything about tables made from it, and no column that only restates
another.

## Files per field

```
Data/fields/<field>/
├── quadrants/                     builder caches, per quadrant and band
│   ├── ztf_c<cc>_q<q>_<b>.parquet   the image's DAOPhot catalog
│   ├── mask_c<cc>_q<q>_<b>.npz      its bad-pixel mask and distance-to-mask map
│   ├── cull_c<cc>_q<q>_<b>.parquet  which detections the peak culling keeps
│   ├── kron_c<cc>_q<q>_<b>.parquet  our Kron photometry on it
│   ├── epsf_c<cc>_q<q>_<b>.npz      its ePSF (build; read by the blend grids and the forced photometry)
│   └── blend_c<cc>_q<q>_<b>.npz     its blend grid (build; read by the filter)
├── ztf_g.parquet                  ┐
├── ztf_r.parquet                  │ builder (Extracting.field_tables)
├── ztf_i.parquet                  │
├── ztf.parquet                    │
├── ps1.parquet                    │
├── merged.parquet                 ┘ the ZTF objects and PS1 objects joined on their match: what the filter reads
├── filter/                        filter (Filtering.filter_field run), rewritten each run
│   ├── objects.parquet              merged + annotations + outcome
│   ├── in_both_candidates.parquet
│   ├── in_ztf_candidates.parquet
│   ├── in_pstarr_candidates.parquet
│   ├── quality_ztf.csv, quality_ps1.csv   each survey's quality checks, per band (`quality_table`)
│   ├── sort.csv                     compared bands against catalog (`sort_table`)
│   ├── steps.csv                    objects and bands left after every step, per stage and catalog (`Tally.table`)
│   └── envelope_<point|extended>_<b>.npz
└── review/                        notebooks only
```

## `ztf_{b}`: one row per DAOPhot source (`band_catalog`, `dedupe_band`)

| column | meaning |
|---|---|
| `qrow` | row in the image's `refpsfcat` |
| `ra`, `dec` | N (`refpsfcat` `ra`, `dec`) |
| `x`, `y` | N (`refpsfcat` `xpos`, `ypos`; 1-based reference px) |
| `mag` | N (`refpsfcat` `mag` + header MAGZP) |
| `magerr` | N (`refpsfcat` `sigmag`) |
| `snr` | N (`refpsfcat` `snr`) |
| `chi` | N (`refpsfcat` `chi`) |
| `sharp` | N (`refpsfcat` `sharp`) |
| `flags` | N (`refpsfcat` `flags`) |
| `magzp` | N (refpsfcat header MAGZP) |
| `gpctsig` | N (refimg header GPCTSIG: robust pixel scatter, DN) |
| `medpunc` | N (refimg header MEDPUNC: median of the pipeline's pixel uncertainties, DN) |
| `maglim_header` | refimg header MAGLIM: the reference pipeline's limiting magnitude, median catalog mag over 3.0 ≤ S/N ≤ 5.5 (~0.35 mag fainter than `mag_5sigma`; kept for reference) |
| `mag_5sigma` | the catalog's 5σ depth: median `mag` of its sources with 4.5 ≤ S/N ≤ 5.5 (`catalog_m5`) |
| `ccd` | CCD measured in |
| `qid` | quadrant measured in |
| `nan_dist_px` | px to the nearest masked pixel |
| `sky` | residual sky at the source, Jy/arcsec²: our 64″ background model there minus its median over the image (`residual_sky`) |
| `kron_mag` | our Kron magnitude on the ZTF image |
| `kron_magerr` | its error |
| `kron_radius_arcsec` | Kron radius R1, arcsec |
| `kron_aperture_arcsec` | Kron aperture radius 2.5 R1, arcsec |
| `kron_sky_radius_arcsec` | sky radius, arcsec |
| `kron_masked_frac` | masked fraction of the Kron aperture |
| `kron_flag` | bits (`Extracting.kron.FLAG_*`), below; any of 1, 16, 32, 64, 1024 (`FLAG_NO_KRON`): no Kron magnitude |
| `kron_floor_arcsec` | the quadrant's R1 floor |
| `kron_basin_px` | area of the segmentation basin at the detection, pixels (NaN: absorbed, or in no basin) |
| `n_duplicates_dropped` | overlap duplicates dropped from the table |

`kron_flag` bits (`Extracting.kron.FLAG_MEANINGS`; `kron.flag_names(value)` lists the bits set in a value):

| bit | name | meaning |
|---|---|---|
| 1 | `FLAG_NO_RADIUS` | the first moment is undefined: no Kron |
| 2 | `FLAG_AT_FLOOR` | radius raised to the image's floor |
| 4 | `FLAG_FAINT_CAP` | faint peak: radius capped at the window |
| 8 | `FLAG_TRUNCATED` | aperture cut at the maximum radius |
| 16 | `FLAG_NEGATIVE` | flux ≤ 0: no magnitude |
| 32 | `FLAG_NOT_ATTEMPTED` | PSF S/N < 5 (`SEED_SNR_MIN`): not measured |
| 64 | `FLAG_ABSORBED` | not a seed, and inside another source's basin: not measured |
| 128 | `FLAG_STAR_BASIN` | the basin at its position is a bright star's core |
| 256 | `FLAG_SHARED_BASIN` | measured in a basin it owns with another source (a seed on the same pixel, or a star's core) |
| 512 | `FLAG_NO_BASIN` | measured, but below the segmentation threshold: no basin of its own |
| 1024 | `FLAG_OFF_IMAGE` | position outside the image: not measured |

## `ztf`: one row per ZTF object (`merge_bands`, `ztf_coverage`, `annotate_ps1_coverage`)

| column | meaning |
|---|---|
| `ra`, `dec` | S/N-weighted mean of the detections |
| `{b}_idx` | row in `ztf_{b}` (−1 none) |
| `{b}_sep` | that row's offset, arcsec |
| `{b}_covered` | on a valid pixel of some b image |
| `{b}_ccd`, `{b}_qid` | chosen covering image: valid, then ≥ 5 px from a mask, then deepest (−1 none) |
| `{b}_nan_dist_px` | that image's px to a mask, in quarter-pixel steps rounded up, capped at 63.75 |
| `{b}_maglim_header`, `{b}_gpctsig`, `{b}_medpunc`, `{b}_mag_5sigma` | that image's depth, as in `ztf_{b}` |
| `{b}_ps1_covered` | a PS1 object measured in b within 1′ |

## `ps1`: one row per PS1 stack object in the field (`ps1_stack.clean`, `ps1_field`)

PS1 writes −999 (`ps1_stack.MISSING`) wherever it has no value. In float columns (magnitudes, fluxes, positions, …)
it is NaN here; integer columns (`{b}infoFlag*`, `{b}nFrames`, `nStackObjectRows`, and the `ps1_…` / `{b}_ps1_…`
flags and counts carried from them below) keep −999 as PS1 wrote it. Read those only through `ps1_stack.flag_set`
(a missing value sets no bit; raw, −999 has nearly every bit set) and `ps1_stack.count` (a missing count is NaN).

| column | meaning |
|---|---|
| `PanSTARR_ID` | N (`objID`) |
| `ra`, `dec` | stack position, mean where none |
| `raMean`, `decMean`, `raMeanErr`, `decMeanErr` | N |
| `raStack`, `decStack`, `raStackErr`, `decStackErr` | N |
| `epochMean` | N |
| `qualityFlag`, `objInfoFlag` | N |
| `primaryDetection` | N (wrong in DR2 per MAST; unused) |
| `nStackObjectRows`, `nStackDetections`, `nDetections`, `ng`, `nr`, `ni` | N |
| `projectionID`, `skyCellID` | N (the object's best row) |
| `n_rows`, `n_primary_rows` | stack rows of the object, of which primary |
| `n_objids` | PS1 objIDs merged into the object: 1, or more where PS1 split one source into objIDs within 0.5″ (`ps1_stack.MERGE_ARCSEC`) |
| `{b}PSFMag`, `{b}PSFMagErr`, `{b}PSFFlux`, `{b}PSFFluxErr` | N (the band's best row) |
| `{b}KronMag`, `{b}KronMagErr`, `{b}KronFlux`, `{b}KronFluxErr`, `{b}KronRad` | N |
| `{b}infoFlag`, `{b}infoFlag2`, `{b}infoFlag3` | N |
| `{b}psfQfPerfect`, `{b}ExtNSigma`, `{b}psfChiSq` | N |
| `{b}nFrames` | N (stack input frames) |
| `{b}sky`, `{b}Epoch` | N |
| `{b}_row` | N (`uniquePspsSTid` of the band's row) |
| `{b}_projcell`, `{b}_skycell` | N (`projectionID`, `skyCellID` of the band's row) |
| `{b}_detected` | not forced (`flag_set(infoFlag2, 4)` false), finite flux, error > 0 |
| `{b}_n_stack_det` | the object's stack rows (all objIDs merged into it) that detected it in b (`{b}_detected`) |
| `{b}_n_single` | its single-exposure detections in b: `n{b}` summed over the objIDs merged into it (MISSING as 0); `nStackDetections`, `nDetections`, `n{b}` above are the best row's objID's alone |
| `{b}_covered`, `{b}_ccd`, `{b}_qid`, `{b}_nan_dist_px`, `{b}_maglim_header`, `{b}_gpctsig`, `{b}_medpunc`, `{b}_mag_5sigma` | ZTF at the PS1 position, as in `ztf` |

## `merged`: one row per object (`match_ps1`; `merge_tables`; `nearest_other`)

Every ZTF object with its PS1 match, then every PS1 object no ZTF object draws on. Values as measured or catalogued, no error floor.

The match is made band by band (`match_ps1`): in each band the ZTF objects are matched to the PS1 rows detected in that
band, mutual nearest within 1.5″, from the object's own detection in the band. PS1 can list one source as several
entries with different bands in each, so an object's bands can come from different PS1 rows (`{b}_ps1_idx`); its
object-level PS1 columns come from the row it matched in the most bands (`ps1_idx`). A band matched to nothing takes that
row's values (usually forced), unless another ZTF object holds the row's detection there: then the band has no PS1
values. An object matched in no band falls back to the PS1 rows with no g, r, i detection.
−1 / NaN / 0 where a survey has nothing.

| column | meaning |
|---|---|
| `ra`, `dec` | ZTF object position; PS1 position for PS1-only rows |
| `ztf_idx` | row in `ztf` (−1 none) |
| `ps1_idx` | the object's PS1 row in `ps1`: the one matched in the most bands (−1 none) |
| `match_sep_arcsec` | separation of the band match to that row, from the ZTF detection in the band (NaN unmatched) |
| `ztf_own_peak` | the ZTF object matches PS1 or psphot's culling kept it (kept in ≥ 2 bands, or in its only band); False: a peak on a brighter object's light, which the filter compares in no band. True where there is no ZTF object |
| `ps1_ra`, `ps1_dec` | the PS1 object's position (this and the `ps1_…` columns below: the object's PS1 row, `ps1_idx`) |
| `ps1_objid` | N (`objID`) |
| `ps1_qualityFlag` | N (`qualityFlag`) |
| `ps1_nStackDetections` | N (`nStackDetections`) |
| `ps1_nDetections` | N (`nDetections`): detections in single exposures, over all PS1 filters. 0 for an object found only on the stacks |
| `ps1_n_primary_rows` | N (`n_primary_rows`: stack rows with infoFlag3 STACK_PRIMARY in any band they measured) |
| `ps1_epoch` | Julian year of the PS1 position: mean of the g, r, i stack epochs (`{b}Epoch`), else `epochMean`; NaN without a PS1 object. The Gaia match of a PS1-only object is made at this epoch |
| `{b}_ccd`, `{b}_qid` | image the band is judged in: the detection's, else the chosen covering one |
| `{b}_ztf_covered` | on a valid pixel of some b image |
| `{b}_ztf_nan_dist` | that image's px to a mask: exact at a detection, else in quarter-pixel steps capped at 63.75 (`ztf` `{b}_nan_dist_px`) |
| `{b}_ztf_maglim_header`, `{b}_ztf_gpctsig`, `{b}_ztf_medpunc`, `{b}_ztf_mag_5sigma` | that image's depth, as in `ztf_{b}` |
| `{b}_ztf_psf` | N (DAOPhot `mag`) |
| `{b}_ztf_psf_err` | N (DAOPhot `sigmag`) |
| `{b}_ztf_snr` | N (DAOPhot `snr`) |
| `{b}_ztf_sharp` | N (DAOPhot `sharp`) |
| `{b}_ztf_sky` | residual sky at the detection, Jy/arcsec² (`ztf_{b}` `sky`) |
| `{b}_ztf_chi` | N (DAOPhot `chi`: PSF-fit residual RMS over the RMS expected from the noise model, inside the fitting radius) |
| `{b}_ztf_flags` | N (DAOPhot `flags`) |
| `{b}_ztf_kron`, `{b}_ztf_kron_err` | our Kron magnitude and error: of the detection (none below PSF S/N 5, `SEED_SNR_MIN`), else of the object's own seeded basin (`{b}_ztf_kron_seeded`) |
| `{b}_ztf_kron_masked` | masked fraction of the Kron aperture |
| `{b}_ztf_kron_rap` | Kron aperture radius, arcsec (2.5 R1, measured on the ZTF image) |
| `{b}_ztf_basin_px` | area of the segmentation basin the detection owns, pixels (`kron.segment`) |
| `{b}_ztf_kron_seeded` | no detection in b, but the object matches PS1 and has a detection at PSF S/N >= 5 in another band, so `kron_pass` seeded its position in b's image and the Kron columns are that measurement; the filter counts it as a ZTF measurement of an extended object (`ztf_detected`) |
| `{b}_ps1_idx` | row in `ps1` the band's PS1 values come from (−1 none; can differ from `ps1_idx`) |
| `{b}_ps1_objid`, `{b}_ps1_ra`, `{b}_ps1_dec`, `{b}_ps1_qualityFlag`, `{b}_ps1_nStackDetections`, `{b}_ps1_nDetections`, `{b}_ps1_n_primary_rows`, `{b}_ps1_epoch` | that row's own identity and quality: the `ps1_…` columns above, for the entry band b comes from (−1 / NaN / 0 none). They differ between bands where PS1 lists the source as several entries |
| `{b}_ps1_nDetections_band` | N (`ng`, `nr`, `ni`): single-exposure detections in band b of the entry band b comes from |
| `{b}_ps1_n_stack_det`, `{b}_ps1_n_single` | that entry's `{b}_n_stack_det` and `{b}_n_single` (0 without a PS1 row): its detections in b over all its stack rows and merged objIDs |
| `{b}_ps1_detected` | not forced photometry |
| `{b}_ps1_psf`, `{b}_ps1_psf_err` | N (`PSFMag`); the magnitude error 2.5/ln10 × `PSFMagErr` (`ps1_stack.mag_err`: PS1 writes 1/(S/N) there) |
| `{b}_ps1_kron`, `{b}_ps1_kron_err` | N (`KronMag`); the magnitude error 2.5/ln10 × `KronMagErr` (as for PSF) |
| `{b}_ps1_flux`, `{b}_ps1_flux_err` | N (`PSFFlux`, `PSFFluxErr`) |
| `{b}_ps1_kron_rad` | N (`KronRad`) |
| `{b}_ps1_psfQfPerfect` | N |
| `{b}_ps1_psfChiSq` | N (`{b}psfChiSq`: reduced χ² of the PSF fit) |
| `{b}_ps1_sky` | N |
| `{b}_ps1_infoFlag`, `{b}_ps1_infoFlag2`, `{b}_ps1_infoFlag3` | N (the band's row; infoFlag3 holds STACK_PRIMARY and STACK_PHOT_SRC) |
| `{b}_ps1_projcell`, `{b}_ps1_skycell` | N (the band row's skycell) |
| `ps1_pos_projcell`, `ps1_pos_skycell` | the skycell whose core holds the position (`ps1_skycells.annotate_skycells`): the stack a band with no PS1 row is judged in; −1 south of the tessellation |
| `ps1_catalog_missing` | N (no PS1 object, in a DR2 missing-data box (grown by 10″) or Dec < −30: `ps1_skycells.annotate_skycells`) |
| `bright_star_d_over_R` | to the nearest G < 13.5 star (`BRIGHT_STAR_G_MAX`), in its mask radii; inf beyond 3 radii of every star (`annotate_bright_stars`) |
| `in_star_spike` | in one of its eight spike strips (`spike_length`; the bleed trail's is longer) |
| `{b}_ps1_nFrames` | N (the object's own stack frames; NaN without a PS1 row, −999 where its row has no band b) |
| `{b}_ps1_covered` | PS1 measured something in b within 1′ |
| `nearest_other_arcsec` | exact angle to the nearest other ZTF or PS1 entry, matched or not, before any filtering; the row's own entries skipped; NaN beyond 60″ (`nearest_other`) |


## `filter/objects`: `merged`, floored and annotated (`prepare_field`, `filter_prepared`)

Every `merged` column (errors and S/N with a 0.01 mag floor, `floor_err`), plus:

| column | meaning |
|---|---|
| `{b}_ps1_meas` | finite PS1 flux with a catalog error > 0 (forced included) |
| `{b}_ps1_snr` | PS1 flux / error |
| `gaia_sep_arcsec` | to the nearest Gaia DR4 source within 1.5″, Gaia moved to the epoch of the object's position (`annotate_gaia`) |
| `gaia_pm`, `gaia_pmra`, `gaia_pmdec` | N (Gaia DR4), mas/yr |
| `gaia_pmra_err`, `gaia_pmdec_err` | N (Gaia DR4), mas/yr |
| `gaia_parallax_over_error` | N (Gaia DR4) |
| `gaia_g` | N (Gaia DR4 `phot_g_mean_mag`) |
| `gaia_source_id`, `gaia_parallax`, `gaia_parallax_err`, `gaia_pmra_pmdec_corr`, `gaia_ruwe`, … | N: the rest of the matched Gaia DR4 row (`GAIA_EXTRA`) |
| `{b}_ztf_blend_arcsec`, `{b}_ztf_blend_dmag` | for a PS1 object ZTF's catalog does not have in b, the nearest neighbour ZTF would have merged it into: their separation, and how much brighter the neighbour is (the object's PS1 PSF − the neighbour's ZTF PSF). A neighbour is matched in both surveys and detected by ZTF in b; it hides the object when at least as bright and closer than `{b}_ztf_blend_limit_arcsec` (`annotate_blends`). NaN where nothing hides it. An in_pstarr band with a value is dropped (`Cuts.ztf_resolved`) |
| `{b}_ztf_blend_limit_arcsec` | the separation inside which that neighbour hides the object: the image's blend grid at the two magnitudes and the pair's direction in the image (`Extracting.blend.blend_grid`, saved per image as `quadrants/blend_c<cc>_q<q>_<b>.npz`). The grid is the Kron culling rule (`kron.cull_peaks`) on the pair as the image's ePSF, zero point and segmentation-image noise predict it; an object fainter than the grid's limit (a 5σ peak in the segmentation image) is judged as one at the limit. NaN where nothing hides the object |
| `{b}_ztf_rec75_limit` | ZTF's 75% point-source recovery limit of the image the band is judged in, from `{b}_ztf_mag_5sigma` and `{b}_ztf_gpctsig` / `{b}_ztf_medpunc` (`ztf_recovery_mag`, `annotate_limits`; the 75 follows `LIMIT_COMPLETENESS`, `limit_col`) |
| `{b}_ps1_rec75_limit` | PS1's, from the stack's injection test; NaN where the band has no stack or it never reaches 75 % (the band is uncovered, `ps1_checks`) |
| `{b}_ztf_status`, `{b}_ps1_status` | D (S/N ≥ 5), L (below), U (nothing measured), X (fails quality) (`assign_catalogs`) |
| `{b}_cat` | 0 ZTF vs PS1, 1 ZTF vs PS1 limit, 2 PS1 vs ZTF limit, −1 none |
| `catalog` | 0 in_both, 1 in_ztf, 2 in_pstarr, −1 not comparable |
| `catalog_reason` | why −1 |
| `{b}_extendedness` | (PSF − Kron − 0.05)/σ, inverse-variance over both surveys; a survey's band with PSF fainter than 21 enters with its excess capped at 0 (point-like) |
| `point_source` | not extended: extended needs `{b}_extendedness` > 5σ in ≥ 2 measured bands and each survey that measures both magnitudes > 3σ on its own in ≥ 2 of its bands (`point_source`); a band fainter than PSF 21 in a survey counts toward both as a point-like measurement; from here on every step reads PSF photometry for a point source and Kron for an extended object (`band_photometry`), never the other |
| `{b}_ztf_use_meas` | ZTF's limit side uses its own sub-threshold measurement |
| `{b}_ps1_use_forced` | PS1's limit side uses its own forced / sub-threshold measurement |
| `{b}_dmag` | ZTF − PS1 of the compared magnitudes (`annotate_sigma`) |
| `{b}_sigma` | σ against the band's envelope for the object's morphology (point or extended); against a limit, clipped at 0 on the side the limit cannot test; NaN where nothing is compared |
| `{b}_dropped_by` | the step that dropped the band, or `kept` (`Tally.annotate`). When an object falls below two bands at a step, its remaining bands are recorded as dropped by that step too. A candidate's `kept` bands are the ones with \|σ\| > 3 |
| `outcome` | `candidate`, or `dropped: <step>`, the step at which the object fell below two bands. Every object that was an in_pstarr candidate before the forced photometry is re-judged and carries the prefix `forced ZTF: ` (so an in_pstarr candidate reads `forced ZTF: candidate`) |
| `{b}_ztf_forced` | the band's ZTF side is a forced PSF fit at the PS1 position (`rejudge_forced`, `apply_forced`): `{b}_ztf_psf`, `_psf_err` and `_snr` hold it, with flags 0 and chi, sharp NaN. Absent if no forced fit ran |
| `{b}_ztf_forced_flux`, `_flux_err`, `_snr`, `_chi`, `_nearest_arcsec`, `_corr` | the fit's own result (`Extracting.psf.forced_ztf`; no error floor), NaN where not fit |

Derived in the filter, not stored: ZTF detection (`ztf_detected`), compared magnitudes (`compared_magnitudes`),
polar-skycell badness (`ps1_skycell_bad`), the bright-star mask (`bright_star_masked`), Gaia
significances (`gaia_population_ok`).

## `filter/<catalog>_candidates`

The `objects` rows that pass, plus:

| column | meaning |
|---|---|
| `n_big_dmag_bands` | bands with \|σ\| > 3 among those no check dropped |

`catalog` here is the name, not the code.
