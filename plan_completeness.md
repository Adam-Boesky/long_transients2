# Completeness: P(D | m) for each survey

## Goal

For a one-sided band (one survey D, the other not), replace "compare to the other survey's limit" with the probability
that the other survey would have called a constant source D: P(D | m). A miss is then scored by P(miss) = 1 − P(D | m).

Why not a 5σ limit: at the 5σ magnitude a 5σ detector misses half of all sources, so a non-detection there is a coin
flip. The 90% recovery magnitude is the 90%-confidence statement; P(D | m) is the full version of it.

Currently `{b}_ztf_rec90_limit` / `{b}_ps1_rec90_limit` come from cross-matching each survey against the other's clean detections.
Problems found in field 860:

- ZTF r: PS1's S/N ≥ 5 references run out at ~23.1 mag while ZTF still recovers 93–95%, so 58/64 quadrants never cross
  90% and fall back to the field value.
- PS1: recovery counts any PS1 magnitude, including forced photometry triggered by another band, so the limit is ~0.8
  mag too deep in g and r (the direction that makes false in_ztf candidates).

## PS1: published injection-recovery

PS1 DR2 `StackDetEffMeta` (Flewelling et al. 2020, ApJS 251, 7, Table D29), joined to `StackMeta` on `stackImageID`.

- One row per stack (skycell × filter), every 3π deep stack (`stackTypeID` 1), ~200k per filter.
- 500 fake PSF sources per bin, 13 bins at fixed offsets from `magref` (−2 … +2 mag); `countsNN` recovered.
- `magref` = `StackMeta.detectionThreshold`, ≈ the 50% point.
- Recovered = found by psphot's peak detection in that band's stack (Magnier et al. 2020, ApJS). Forced photometry from
  other bands does not count. Match radius not documented.

Field 860 (420 skycells), injection 90%: g 22.37, r 21.96, i 22.14. Our cross-match with "PS1 detected in band" as
recovery agrees to 0.1–0.25 mag.

P(D | m) for an object: interpolate its stack's recovered fraction at m.

## ZTF: model from the reference pipeline's own settings

ZTF publishes no recovery efficiency for reference images or catalogs (Masci et al. 2019; ZSDS Explanatory Supplement);
published injections are single-epoch difference imaging, a different pipeline. The reference pipeline log
(`refimlog.txt`, one per quadrant) gives the catalog's selection; field 860 r c03 q2:

| step | rule | left |
|---|---|---|
| DAOPhot find | 2σ peak, FWHM 1.83 px | 189,008 |
| cosmic-ray cut | 0 ≤ sharp ≤ 1 | 172,634 |
| ALLSTAR PSF fit | fit converges | 99,276 |
| catalog filter | PSF-fit S/N > 3 | 55,201 |

- Catalog S/N uses the model pixel noise (`MEDPUNC` ≈ `refunc`, 0.91 DN); DAOPhot's sky estimate on the same image is
  1.60 DN. Header `GPCTSIG / MEDPUNC` over 860's 192 quadrants: g 1.89, r 1.85, i 1.26 (median) — about the size of
  the excess depth seen in the recovery curves (g ~2.1, i ~1.4).
- MAGLIM = median magnitude of catalog sources at 3 ≤ S/N ≤ 5.5 (log), not 4.5–5.5 as in Masci et al. 2019.

Model (Gaussian noise; threshold on the catalog's model S/N, scatter with the true noise):

```
P(D | m) = ε · Φ( (F(m) − F₅) / (η F₅ / 5) )
```

- F₅: flux at the quadrant's S/N = 5 magnitude, from its `refpsfcat` S/N–magnitude relation.
- η = GPCTSIG / MEDPUNC, from the quadrant's `refimg` header.
- ε: bright-end plateau, measured (below). No free threshold.

Derivation and references: the detection-probability page (artifact), Budavári, Szalay & Loredo 2017 Eq. 3.

## ε, the plateau

Fraction of clean references the other survey records at bright magnitudes, where flux is not the limit: blends,
masking, failed PSF fits. Measured, not assumed — ε = 1 is not conservative.

- It caps a miss's significance: P(miss) ≥ 1 − ε. ε 0.99 → 2.3σ, 0.998 → 2.9σ, 0.9999 → 3.7σ.
- 860, ZTF r, clean PS1 references at 18–21.5 mag: 99.7–100% recovered, so ε ≈ 0.997–0.999.
- Measure per band (maybe per field) from the clean references.
- The causes are object-wide (a blend affects every band), so misses in several bands are correlated.

## Use in the filter

- Two-sided bands: envelope, unchanged.
- One-sided bands: σ = Φ⁻¹(1 − P(D | m)), sign from which survey missed; m is the detecting survey's magnitude
  converted to the other's band (colour term), with the envelope's intrinsic width at that magnitude added in quadrature.
- The |σ| > 3 in ≥ 2 bands, same-sign rule stays as is.

## Data and code

- PS1: `<data>/ps1/stack_deteff_gri.parquet`, one row per g/r/i deep stack: `stackImageID`, `projectionID`,
  `skyCellID`, `band`, `nP2Images`, `crval1`, `crval2`, `magref`, `nInjected`, `counts01`–`counts13`; offsets in file
  metadata. One CasJobs query (`fetch_stack_deteff`), temp name then rename. Stack per object: the band row's skycell,
  else nearest stack centre.
- ZTF: two numbers per quadrant and band, computed in the builder next to MAGLIM: the S/N = 5 magnitude and η. Stored in
  `ztf_{b}` per quadrant (or a small per-field quadrant table), carried to objects via `{b}_ccd`/`{b}_qid`.
- Filter: `p_detect(src, b, survey)` and the σ conversion. Stored values stay physical (m₅, η, the stack's counts);
  P(D | m) and σ are derived.

## Validation

- ZTF: predicted 90% points vs the measured crossings in g and i (where references reach far enough), per quadrant.
- PS1: injection 90% vs cross-match with "detected in band" recovery, per quadrant.
- A few more `refimlog.txt` (other bands, fields) to confirm the pipeline settings don't vary.
- Candidates before and after, per catalog.

## Open

- ε for several bands: treat misses as correlated, or require one strong band.
- PS1 "recovered" is a psphot detection; our D is S/N ≥ 5 — close but not identical.
- Extended objects: both models are for point sources.
- Whether `GPCTSIG` includes faint-source confusion as well as noise.
- Where the module and the MAST client live.
