'''
Benchmark of adora_synth on whatever device JAX sees (GPU, or CPU with JAX_PLATFORMS=cpu).

    python tools/benchmark.py <MURaM snapshot folder> <iteration> [n_columns] [refine] [batch]
    e.g. python tools/benchmark.py /dat/milic/3D/3D_full_subdomain 0 4096 4 128

1. One FAL-C column (82 points, 201 wavelengths): first call (compilation + run) and warm call.
2. n_columns MURaM columns (Fe I 630 pair, 201 wavelengths) with synth_columns: first and second pass, ms per column.
'''

import os
import sys
import time

import numpy as np

import adora_synth as ad

import jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path, it = sys.argv[1], int(sys.argv[2])
ncol = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
refine = int(sys.argv[4]) if len(sys.argv) > 4 else 4
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 128

dev = jax.devices()[0]
print(f"JAX {jax.__version__}, device {dev.device_kind} ({dev.platform}), {os.cpu_count()} CPU threads visible")

lines = ad.read_linelist(os.path.join(ROOT, "linelists", "fe_6301_6302_mihi.linelist"), verbose=False)
waves = ad.air_to_vac(np.linspace(630.10, 630.30, 201))

# 1. FAL-C
z, T, ne, nh, vt = np.loadtxt(os.path.join(ROOT, "examples", "falc.txt"), unpack=True)
Pg = ad.pg_from_ne_nh(T, ne, nh)
n = z.size
args = (z, T, Pg, np.zeros(n), np.full(n, 0.1), np.full(n, 0.5), np.zeros(n))
fn = jax.jit(lambda *a: ad.stokes(lines, waves, *a))

t0 = time.time()
fn(*args).block_until_ready()
t1 = time.time()
for _ in range(5):
    fn(*args).block_until_ready()
t2 = time.time()
print(f"FAL-C column: first call {t1 - t0:.2f} s, warm {(t2 - t1) / 5 * 1e3:.1f} ms")

# 2. MURaM columns
side = int(np.ceil(np.sqrt(ncol)))
atm = ad.muram.read_columns(path, it, slice(0, side), slice(0, side))
cols = [atm[k].reshape(-1, atm[k].shape[-1])[:ncol] for k in ("T", "Pg", "vz", "b", "gb", "cb")]
nz = cols[0].shape[1]

for p in ("first pass (incl. compilation)", "second pass"):
    t0 = time.time()
    I = ad.synth_columns(lines, waves, atm["z"], *cols, refine=refine, batch=batch, progress=False)
    dt = time.time() - t0
    print(f"MURaM {ncol} columns, {nz} layers x{refine} = {refine * (nz - 1) + 1} RT layers, batch {batch}: {p} {dt:.1f} s "
          f"= {dt / ncol * 1e3:.2f} ms/column")

print(f"finite {np.isfinite(I).all()}")
if dev.platform == "gpu":
    print(f"peak GPU memory {dev.memory_stats()['peak_bytes_in_use'] / 1e9:.1f} GB")
