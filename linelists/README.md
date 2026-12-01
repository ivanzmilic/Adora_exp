# Line lists

Kurucz format, one line per row. The van der Waals field (columns 93–98) holds either ABO as σ.α (positive, VALD
convention: σ in a0² at 10 km/s, α the velocity exponent) or log γ6/n_H [cgs] at 10⁴ K (negative), which the code scales
by (T/10⁴ K)^0.3.

| file | lines | calibration |
|---|---|---|
| `fe_6301_6302_mihi.linelist` | Fe I 630.15, 630.25 nm | MURaM (3D_full_subdomain, it 1500) against the MiHI mean spectrum, veil 0 (Adora `pinn_plus_time`, 2026-10-26). ABO σ 840 / 856, α 0.24 |
| `fe_cr_5247_5250_fts.linelist` | Fe I 524.71, Cr I 524.76, Fe I 525.02, 525.06 nm | MURaM (3D_full_subdomain, it 0) against the Hamburg FTS atlas at R = 200 000 (`/dat/milic/FISS_sp/calibration`, 2026-10-15). ABO for the two s–p Fe I lines; van der Waals × 5.3 (Cr I), × 2.1 (Fe I 525.06) |
| `fe_cr_5247_5250_fissp_v72.linelist` | the same | MURaM against the FISS-SP mean spectrum with veil 7.16 % and FWHM 31 mÅ (used by the FISS-SP inversions v8). van der Waals × 3.5 (Cr I), × 2.3 (Fe I 525.06) |

## Transfer to adora_synth (2026-11-27)

The calibrations were made with Adora's line opacity, which differs from adora_synth in three ways:
- every line got Fe I populations, i.e. the Fe ionization balance and partition function (with the element's own abundance);
- Irwin's Fe partition functions and an Fe IP of 7.870 eV were used;
- the damping did not depend on temperature.

To carry the calibrations over (`tools/transfer_calibration.py` on the `pinn_develop` branch, which needs the research
code), the mean disk-centre spectrum of 48 × 48 MURaM columns was synthesized with the calibrated Adora setup. Then log gf was refitted in adora_synth until each line's equivalent width matched it
(to < 10⁻⁴). The van der Waals factors of the non-ABO lines were converted to give the calibrated γ6 at 5500 K.

| file | log gf, Adora calibration → adora_synth |
|---|---|
| `fe_6301_6302_mihi` | −0.789, −1.330 → −0.810, −1.351 |
| `fe_cr_5247_5250_fts` | −5.187, −2.194, −5.152, −2.295 → −5.209, −1.921, −5.173, −2.312 |
| `fe_cr_5247_5250_fissp_v72` | −5.178, −2.154, −5.148, −2.287 → −5.200, −1.880, −5.169, −2.305 |

Cr I moves by +0.27 dex, because Adora used Fe ionization and partition functions for it. The details are in
`transfer_calibration.json`. Only the equivalent widths were matched. Line shapes can still differ slightly where the
damping changed (the T^0.3 scaling of the non-ABO lines). A full recalibration against the observed spectra with
adora_synth would remove that.
