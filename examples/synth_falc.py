'''
Simple python script that calculates the Stokes spectrum of the two Fe I lines at 630 nm from the 1D FAL-C model,
with a constant 1 kG field. It does not need any data, so it is the first thing to run after the installation.
It runs the same on a CPU and on a GPU (a few seconds either way).

    python synth_falc.py
'''

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")             # On the server we can't open a window, so we only save the figure
import matplotlib.pyplot as plt

import adora_synth as ad          # This also switches JAX to float64, so import it before making any JAX arrays

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(THIS_DIR)

# LOADING THE MODEL ATMOSPHERE:
# -----------------------------------------------------------------------------------------------------------------------
# FAL-C comes as height, T, ne, nHtot and vturb, with the bottom first. The synthesis takes the gas pressure and gets
# ne and nHtot from the EOS itself, so we first turn (T, ne, nHtot) into Pg.

z, T, ne, nh, vturb = np.loadtxt(os.path.join(THIS_DIR, "falc.txt"), unpack=True)
Pg = ad.pg_from_ne_nh(T, ne, nh)

# FAL-C has no velocity and no magnetic field, so we set them by hand:
nz = z.size
vz = np.zeros(nz)                         # m/s, positive = towards us (blueshift)
b = np.full(nz, 0.1)                      # Tesla, so 1 kG
gb = np.full(nz, np.radians(30.0))        # inclination to the line of sight
cb = np.full(nz, 0.0)                     # azimuth

# Simple debug print of the model
print(f"FAL-C: {nz} points from {z[0] / 1e3:.0f} to {z[-1] / 1e3:.0f} km")
for name, a in (("T", T), ("Pg", Pg), ("vturb", vturb)):
    print(f"  {name:5s} min={a.min():.3e} max={a.max():.3e}")

# RADIATIVE STUFF, LINES, WAVELENGTHS ETC:
# -----------------------------------------------------------------------------------------------------------------------
# The line list is in the Kurucz format: log gf calibrated on MURaM against the MiHI mean spectrum, ABO broadening
# (see linelists/README.md). Wavelengths are set in air and converted to vacuum, which the code uses everywhere.

lines = ad.read_linelist(os.path.join(REPO, "linelists", "fe_6301_6302_mihi.linelist"))

waves = ad.air_to_vac(np.arange(630.05, 630.35, 0.001))      # nm

# SYNTHESIS:
# -----------------------------------------------------------------------------------------------------------------------
# One column in, Stokes (4, n_lambda) out, in kW m^-2 nm^-1 sr^-1. FAL-C is finely sampled, so no height refinement.

I = np.asarray(ad.stokes(lines, waves, z, T, Pg, vz, b, gb, cb, vturb=vturb))

print(f"I_c = {I[0, 0]:.3f} kW m^-2 nm^-1 sr^-1, line core I/I_c = {I[0].min() / I[0, 0]:.3f}, "
      f"max |V|/I_c = {np.abs(I[3]).max() / I[0, 0]:.3f}")

# PLOTTING:
# -----------------------------------------------------------------------------------------------------------------------

fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), layout="constrained")

for s in range(4):
    axs[s].plot((waves - 630.0) * 1e3, I[s] / I[0, 0], color="k")
    axs[s].set(title="IQUV"[s] + " / I_c", xlabel="vacuum wavelength - 630 nm [pm]")

fig.savefig(os.path.join(THIS_DIR, "synth_falc.png"), dpi=120)
print("saved synth_falc.png")
