'''
Simple python script that calculates the Stokes spectra of a few photospheric lines for a patch of a MURaM snapshot,
column by column (1.5D), for a chosen wavelength grid and viewing angle mu = cos(theta).

Usage:
    python synth_muram.py <snapshot folder> <iteration> <output.npy> [mu] [phi in degrees]
    e.g. python synth_muram.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy           (disk centre, mu = 1)
         python synth_muram.py /dat/milic/3D/3D_full_subdomain 0 stokes_mu05.npy 0.5  (mu = 0.5)

It runs on a GPU if JAX sees one, otherwise on the CPU. On a shared machine, pick one free GPU before starting:
    export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false

The output is float32 (n_x, n_y, 4, n_lambda) in kW m^-2 nm^-1 sr^-1, plus a quick-look figure <output>.png.
Coordinates: x and y are horizontal, z is vertical (up). The reader transposes the MURaM cube to this notation:
x = MURaM y, y = MURaM z, z = MURaM x.
'''

import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")             # On the server we can't open a window, so we only save the figure
import matplotlib.pyplot as plt

import adora_synth as ad          # This also switches JAX to float64, so import it before making any JAX arrays

import jax

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(THIS_DIR)

# ---------------------------------------------------------------------------------

# Actual script:

datapath, iteration = sys.argv[1], int(sys.argv[2])
output = sys.argv[3]

# Viewing angle: mu = cos(theta), theta measured from the vertical (z). phi is the azimuth of the direction towards the
# observer, measured from x towards y (it only matters for mu < 1).
MU = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
PHI = np.radians(float(sys.argv[5])) if len(sys.argv) > 5 else 0.0

# The lines and the wavelength grid (set in air, in nm). Other choices, all in linelists/ (see linelists/README.md):
#   "fe_cr_5247_5250_fts.linelist"       with np.arange(524.66, 525.10, 0.001)    Fe I 524.7, 525.0, 525.06 and Cr I 524.8 nm
#   "fe_cr_5247_5250_fissp_v72.linelist" the same lines, calibrated on the FISS-SP mean spectrum
LINELIST = "fe_6301_6302_mihi.linelist"
WAVES_AIR = np.arange(630.10, 630.30, 0.001)

# Which part of the snapshot we synthesize. 
# For a reference: KIS H100 GPU does a 256 x 256 patch in about a minute;
# A single CPU is ~75x slower, so choose size accordingly BUT you might also use multiple CPUS 
# The batch is the number of columns computed at once: 128 needs ~8 GB on the GPU; 
# On the CPU a smaller one is just as fast and saves memory.

on_gpu = jax.default_backend() == "gpu"
step = 1

batch = 16 # Just to be safe

XS = slice(0, 256, step)          # x range of the patch
YS = slice(0, 256, step)          # y range of the patch
ZS = slice(None)                  # Vertical (z) range. All layers for 3D_full_subdomain; for deep cubes crop to the layers
                                  # that you want (look manually where log tau = 0 in continuum is and choose accordingly))

# LOADING THE MURaM CUBE:
# -----------------------------------------------------------------------------------------------------------------------
# Everything comes back in SI, as (x, y, z) arrays with the bottom first (so opposite from convenctional RT codes):

# T [K], Pg [Pa], vz [m/s, line of sight, positive towards us], b [T], gb (inclination to the line of sight) and cb
# (azimuth) [rad], and z [m], the distance along the ray.
# For mu < 1 the cube is tilted first: every layer is shifted sideways so that each inclined ray becomes a column, and
# v and B are projected on the line of sight. Column (i, j) is then the ray that starts at the bottom of cell (i, j).

atm = ad.muram.read_columns(datapath, iteration, XS, YS, ZS, mu=MU, phi=PHI)
nx, ny, nz = atm["T"].shape

print(f"Running on {jax.devices()[0].platform}: {nx} x {ny} columns at mu = {MU}, {nz} points {atm['z'][1] / 1e3:.1f} km apart along the ray")

# Simple debug print of the atmosphere
for k in ("T", "Pg", "vz", "b", "gb", "cb"):
    a = atm[k]
    print(f"  {k:5s} shape={a.shape} min={a.min():.3e} max={a.max():.3e}")

# RADIATIVE STUFF, LINES, WAVELENGTHS ETC:
# -----------------------------------------------------------------------------------------------------------------------
# The line list: log gfs are from Ivan's ongoing work, ABO broadening where available (see linelists/README.md).
# Wavelengths are set in air and converted to vacuum, which the code uses everywhere, nothing to worry about.

lines = ad.read_linelist(os.path.join(REPO, "linelists", LINELIST))

waves = ad.air_to_vac(WAVES_AIR)      # nm

# Refinement of the atmosphere for the radiative transfer:
# The solver sometimes creates artifacts: on the native MURaM grid (16 km here) the intensity can be off by 6 % rms. 
# We refine every layer so that the steps in the radiative transfer are at most 4 km (x4 at mu = 1: 0.45 % rms, 1.3 % max).
# Inclined rays are longer (16 km / mu between the layers), so they get more sublayers.

refine = ad.auto_refine(atm["z"])
print(f"Every layer is split into {refine} for the radiative transfer")

# SYNTHESIS:
# -----------------------------------------------------------------------------------------------------------------------
# synth_columns takes the columns as (n_columns, nz) arrays and sends them to the device `batch` at a time.
# the solver does not care about x,y
cols = [atm[k].reshape(-1, nz) for k in ("T", "Pg", "vz", "b", "gb", "cb")]

t0 = time.time()
I = ad.synth_columns(lines, waves, atm["z"], *cols, refine=refine, batch=batch)
print(f"{I.shape[0]} columns in {time.time() - t0:.0f} s")

# Save the result: back to the map shape (n_x, n_y, 4, n_lambda)
I = I.reshape(nx, ny, 4, waves.size)
np.save(output, I)

# Quick analysis and a figure: mean continuum, contrast, V/Ic map, mean I/Ic spectrum
# -----------------------------------------------------------------------------------------------------------------------

Ic = I[:, :, 0, 0]
print(f"mean continuum {Ic.mean():.3f}, contrast {Ic.std() / Ic.mean() * 100:.1f} %, all finite: {np.isfinite(I).all()}")

w0 = np.round(waves.mean(), 1)        # reference wavelength for the plot axis

fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")

axs[0].imshow(Ic.T, origin="lower", cmap="gray")
axs[0].set(title=f"continuum intensity, mu = {MU}", xlabel="x [cells]", ylabel="y [cells]")

v = (I[:, :, 3].sum(axis=-1) / Ic).T
m = np.abs(v).max()
axs[1].imshow(v, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m)
axs[1].set(title="V summed over wavelength / I_c", xlabel="x [cells]")

axs[2].plot((waves - w0) * 1e3, (I[:, :, 0] / Ic[..., None]).mean(axis=(0, 1)), color="k")
axs[2].set(title="mean I / I_c", xlabel=f"vacuum wavelength - {w0} nm [pm]")

fig.savefig(os.path.splitext(output)[0] + ".png", dpi=110)
print("saved", os.path.splitext(output)[0] + ".png")
