## Adora: Automatic Differentiation fOr Response functions using jAx

Differentiable radiative transfer in JAX. This branch contains:

* **`adora_synth/`**: LTE synthesis of polarized line profiles (Stokes I, Q, U, V) for MURaM cubes or any 1D model,
  column by column (1.5D), at any viewing angle, on a GPU or a CPU. Everything is differentiable.
  This README is mostly about it.
* **`examples/`**: two demos, `synth_falc.py` (1D model, the first thing to run) and `synth_muram.py` (MURaM cube),
  plus `synth_muram_pool.py`, the MURaM demo on all cores of a CPU machine.
* **`linelists/`**: calibrated line lists (Fe I 630 nm pair; Fe I / Cr I at 525 nm).
* **`eos_mlp/`**: the neural-network equation of state (how it was trained and validated) and **`formal_solvers/`**:
  the first-order (linear) short-characteristics solvers (and their validation). `adora_synth` uses both.
* The original Adora proof of concept (1D inversions of Stokes I and V, see the last section).

## Install

Two conda environment files. Each creates an environment with everything in this repository and installs
`adora_synth` in it (editable, from this folder):

```
conda env create -f environment-gpu.yml     # Linux + NVIDIA GPU (driver for CUDA 12, >= 525): env `adora-gpu`, ~2 min, 5.9 GB
conda env create -f environment-cpu.yml     # any machine, CPU only: env `adora-cpu`, ~2 min, 1.3 GB
conda activate adora-gpu                    # or adora-cpu
```

JAX brings its own CUDA libraries, so nothing else needs installing. Use a GPU that is fast in float64 (A100, H100,
B100). The GPU environment also runs on the CPU. When no GPU is visible, JAX first prints a long `CUDA_ERROR_NO_DEVICE`
traceback and then carries on, correctly, on the CPU; `export JAX_PLATFORMS=cpu` skips the message.

On a shared machine, pick one free GPU first: `export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Quick start

```
cd examples
python synth_falc.py                                                         # FAL-C, 1 kG, no data needed: ~10 s
python synth_muram.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy          # MURaM patch at disk centre (mu = 1)
python synth_muram.py /dat/milic/3D/3D_full_subdomain 0 stokes_mu05.npy 0.5 # the same at mu = 0.5
```

Both demos run unchanged on a GPU or a CPU. On a GPU `synth_muram.py` computes a 256 × 256 patch (about 1 min at
mu = 1, 2 min at mu = 0.5). On a CPU it takes every 4th column of the same patch (64 × 64: 4 min at mu = 1, 8 min
at mu = 0.5).
The lines and the wavelength grid are set at the top of the script.

**Many CPU cores, no GPU** (`adora-cpu` environment, Linux):

```
python synth_muram_pool.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy     # the full 256 x 256 patch on all free cores
```

One JAX process keeps only ~10 CPU cores busy, whatever the machine. `synth_muram_pool.py` instead starts one worker
process per free physical core, so it uses the whole node: the 256 × 256 patch takes ~3.5 min on 2 × 64 cores
(AMD EPYC 7742), against ~1 min on one H100. It checks which cores are busy and only uses the free ones (`--workers N`
sets the number). Output and figure are the same as from `synth_muram.py`.

## How the synthesis of a MURaM cube works

`examples/synth_muram.py` does the following steps; the same calls work in your own scripts.

**1. Read the cube** (`adora_synth/muram.py`).

```python
import adora_synth as ad      # import before creating any JAX array: this switches JAX to float64

atm = ad.muram.read_columns("/dat/milic/3D/3D_full_subdomain", 0, xs=slice(0, 256), ys=slice(0, 256), mu=1.0, phi=0.0)
```

MURaM uses x for the vertical. The reader transposes the cube to the usual notation, **x and y horizontal and z
vertical (up)**: x = MURaM y, y = MURaM z, z = MURaM x, and the same for the components of v and B
(v_x = MURaM v_y, v_y = MURaM v_z, v_z = MURaM v_x, and likewise for B). Everything below uses this notation.

MURaM writes one float32 file per variable, in CGS, with the vertical axis changing fastest. Both the
standard files (`Header`, `eosT`, `eosP`, `result_prim_*`) and the subdomain files (`Header_Sub`, `subdomain_*`) are
recognised. The files are memory-mapped, so only the requested patch is read. `xs` and `ys` select the patch in the two
horizontal directions (a step is allowed, e.g. `slice(0, 256, 4)`), and `zs` can crop the vertical range.
Only T and P_g are needed for the thermodynamics; v and B give the Doppler shifts and the Zeeman effect. The reader
converts everything to SI (P × 0.1, v × 0.01, B_code × √(4π) × 10⁻⁴ T) and returns arrays of shape (n_x, n_y, n_z)
with the bottom first.

**2. Tilt the cube for mu < 1.** For an inclined line of sight (mu = cos θ, θ from the vertical, and azimuth φ measured
from x towards y), every horizontal layer is shifted sideways by (height × tan θ), with linear interpolation
and periodic boundaries. After the shift, each inclined ray is a column again. The velocity and the field are projected
on the line of sight: `vz` becomes the line-of-sight velocity, `gb` the inclination of B to the line of sight, `cb`
its azimuth, and `z` the distance along the ray (height / mu). Column (i, j) is the ray that leaves the bottom layer
at cell (i, j). The image is not resampled: it is in the coordinates of the bottom layer, so it is not foreshortened.
For mu < 1 the reader needs cells outside the patch (up to height × tan θ away; the domain is taken to be periodic),
so it reads more and is slower than for mu = 1 (~7 s for a 256 × 256 patch at mu = 0.5).

**3. Equation of state** (`adora_synth/eos.py`). For every point, n_e comes from (T, P_g) with the MLP of `eos_mlp/`
(trained on the Wittmann LTE EOS, ~0.4 %). Below 3000 K and outside 10⁻⁴–10⁶ Pa, where the MLP was not trained, the
code solves the LTE Saha charge balance of the elements Z = 1–30 instead. Then n_Htot = (P_g − n_e kT) / (kT Σ abundances).

**4. Height refinement** (`adora_synth/synth.py`). The first-order solver needs steps of a few km: on the 16 km MURaM
grid, the intensity is off by 6 % rms (17 % max). Every layer is therefore split into `refine` sublayers before the
radiative transfer (T, v and the Cartesian components of B linear in height, P_g log-linear).
`ad.auto_refine(atm["z"])` picks the smallest number that gives steps ≤ 4 km (×4 at mu = 1, ×8 at mu = 0.5):
0.45 % rms / 1.3 % max of I_c at ×4, 0.09 % / 0.27 % at ×8.

**5. Opacities** (`adora_synth/opacity.py`, `linelist.py`). The line list is in the Kurucz format (see
`linelists/README.md`). Each line gets the LTE population of its own species and stage (Kurucz partition functions),
a Voigt / Faraday–Voigt profile, its own Zeeman pattern (LS coupling) and damping: radiative, Stark, and van der Waals by
hydrogen with **ABO** (Anstee, Barklem & O'Mara) where the line list gives σ and α. The continuum is H⁻ and H I.

**6. Radiative transfer** (`adora_synth/solver.py`). DELO-linear short characteristics (the first-order solver of
`formal_solvers/`), from I = B(T) at the bottom of every column to the top.

**7. Many columns at once.**

```python
lines = ad.read_linelist("linelists/fe_6301_6302_mihi.linelist")
waves = ad.air_to_vac(np.arange(630.10, 630.30, 0.001))       # the code works in vacuum nm
nz = atm["T"].shape[-1]
cols = [atm[k].reshape(-1, nz) for k in ("T", "Pg", "vz", "b", "gb", "cb")]
I = ad.synth_columns(lines, waves, atm["z"], *cols, refine=ad.auto_refine(atm["z"]), batch=128)   # (n_columns, 4, n_lambda)
```

`synth_columns` sends `batch` columns at a time to the GPU (or the CPU). GPU memory is about
0.7 kB × batch × wavelengths × RT points (8.4 GB for batch 128, 201 wavelengths, ×4 refinement of 121 layers).
On the CPU, batch 16 is as fast as 128 and needs much less memory (3.6 GB instead of 18 GB).
For a single column, `ad.stokes(lines, waves, z, T, Pg, vz, b, gb, cb, refine=4)` returns (4, n_lambda); it can be
differentiated with `jax.grad` / `jax.jacrev` (response functions).

### Conventions

| quantity | convention |
|---|---|
| depth | index 0 = deepest point; `z` [m] increases upward (any spacing); for mu < 1, distance along the ray |
| `waves` | vacuum, nm. `ad.air_to_vac(nm)` converts from air |
| `T`, `Pg` | K, Pa |
| `vz` | m/s, along the line of sight, **> 0 = towards the observer = blueshift** |
| `b`, `gb`, `cb` | \|B\| in T; inclination to the line of sight (0 = towards the observer); azimuth around it |
| `vturb` | m/s, optional (default 0) |
| output | kW m⁻² nm⁻¹ sr⁻¹ (FAL-C: I_c(630 nm) = 30.9) |
| not included | NLTE, scattering, molecules, blends outside the line list, gravitational redshift (+636 m/s), instrument profile |

### Speed (`tools/benchmark.py`, 2026-11-27 and 2026-12-01)

Fe I 630 pair, 201 wavelengths, MURaM 3D_full_subdomain (121 layers of 16 km), warm runs.
GPU: one H100 (80 GB); CPU: one process on a 2 × 48-core Xeon Platinum 8468.

| | RT points | GPU | CPU (one process) | GPU / CPU |
|---|---|---|---|---|
| FAL-C, one column | 82 | 10 ms (first call 2 s) | 14 ms (first call 0.8 s) | 1.4 |
| MURaM, native grid | 121 | 0.24 ms/column | 15 ms/column | 60 |
| MURaM, mu = 1, refine × 4 | 481 | 0.73 ms/column (batch 128) | 55 ms/column | 75 |
| MURaM, mu = 0.5, refine × 8 | 961 | 1.3 ms/column (batch 128, 16.7 GB) | 114 ms/column | 90 |

A full 1536² map of this cube takes ~29 min at mu = 1 on one H100. On the CPU, one JAX process uses only part of the
machine (163 ms/column on one core, 55 ms on all 96). Several independent single-core processes scale better, but
that is not included.

### Differences from the original Adora code

`adora_synth` is a separate package, so the original modules (`lineop.py`, etc.) are unchanged. It fixes these issues,
found while working on the inversions:

| original (`lineop.py` etc.) | `adora_synth` | effect |
|---|---|---|
| every line got the Zeeman pattern of the last line in the file | per-line patterns | up to 16 % in I, 15 % in V (MURaM) |
| all lines used Fe I populations | populations of the line's own species and stage | Cr I 524.76 nm: +0.27 dex in log gf |
| Fe partition functions of Irwin, Fe IP 7.870 eV | Kurucz partition functions, IP 7.902 eV (NIST) | 0.6 % of I_c |
| A of line i from the frequency of line N−1−i | line strength from gf (no A needed) | small for the lists here |
| damping without T dependence, no ABO | Stark T^1/6, van der Waals T^0.3 or ABO | ABO: 6 % in I, 3 % in V |
| EOS: MLP only (wrong below 3000 K) | MLP + Saha below 3000 K, with exact derivatives | |
| native grid only, mu = 1 | height refinement, any mu | 6 % rms on 16 km |

With the same physics in both codes, the two agree to 4 × 10⁻⁵ of I_c. Derivatives agree with finite differences to
2 × 10⁻⁷. The tilted rays agree with point-by-point ray tracing on the same rays to 5 × 10⁻⁴ in the mean intensity,
and the projected v and B agree with the Cartesian components to rounding error.

## Files

```
adora_synth/      the synthesis package: muram (reader + tilt), eos, linelist, opacity, solver, synth, atoms, constants
  data/           eos_pg.npz (MLP weights, copied from eos_mlp/), atoms.npz (masses, abundances, ionization potentials,
                  partition functions for Z = 1-92), abo.npz (ABO cross-section tables)
examples/         synth_falc.py, synth_muram.py, falc.txt (FAL-C model)
linelists/        calibrated Kurucz-format line lists, see linelists/README.md
tools/            make_data.py (rebuilds adora_synth/data from Lightweaver and SNAPI's atom.cc), benchmark.py
eos_mlp/          the MLP equation of state: training grid, training, validation (see its README)
formal_solvers/   first-order (linear) scalar and polarized solvers and their validation
*.py (top level)  the original Adora proof of concept (below)
```

Data sources: partition functions, ionization potentials, masses and abundances from the Kurucz tables as distributed
with RH / Lightweaver; the ABO tables from SNAPI (atom.cc), after Anstee & O'Mara 1995, Barklem & O'Mara 1997 and
Barklem et al. 1998. The Zeeman-strength formulas are adapted from Lightweaver (MIT licence, C. Osborne). FAL-C is from
Fontenla et al. 1993.

## The original Adora proof of concept

Proof of concept of Stokes I inversion stuff using Jax

Using
```
- jax==0.7.1
- optax==0.2.5
- jaxopt==0.8.5
- interpax==0.3.10
```

Currently only have populations for Fe I, using the partition functions fo Irwin
(1981). Other Fe I Kurucz lines than the pair specified in
`kurucz_6301_6302.linelist` should work.


TODO:
- [ ] Use a better Van der Waals broadening (e.g. Unsoeld)
- [x] Zeeman splitting
- [x] Polarised formal solver (e.g. DELO-Constant)
- [ ] Partition functions for other elements
- [x] Second order fitter that uses fast gradient calculation (yes, via scipy)
- [x] Reconstruction from nodes/splines -- very basic
- [ ] EOS (neural?)
- [ ] Connecting to PINN for regularisation?
- [ ] Validate values against existing inversion code. -- synthesis validated against Lightweaver

NOTES:
- The `lte_pops.py` script is just a demo, not used for anything.
- `voigt.py` should be ready to go for the full Voigt-Faraday.
- `response_fn.py`: demo of just calculating responses.
- `iterate.py`: LM demo (uses slow gradients).
- `iterate_adam.py`: Uses a first-order ML optimiser.
- `iterate_scipy.py`: Uses the jax compiled jacobian with the scipy trf optimiser.
- `vector_response_fn`: Demo of full Stokes solver calculating responses through DELO-linear
- `nodes.py`: Super basic differentiable node system, used as the basis of an inversion.
- This work has only been tested on CPU, but should also perform well on GPUs with fast fp64 support (e.g. A/H/B100).
- Intensities are in units of kW/(m2 nm sr). Thus emissivities are kW/(m3 nm), and opacities are m-1. All other units are SI.
