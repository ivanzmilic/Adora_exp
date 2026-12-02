'''
MPI version of synth_muram.py: the same synthesis, spread over many CPU cores, one MPI process per core.

Usage:
    mpirun -n <processes> python synth_muram_mpi.py <snapshot folder> <iteration> <output.npy> [mu] [phi in degrees]
    e.g. mpirun -n 64 python synth_muram_mpi.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy
         mpirun -n 64 python synth_muram_mpi.py /dat/milic/3D/3D_full_subdomain 0 stokes_mu05.npy 0.5

Rank 0 (the overseer) reads the cube and hands out small groups of columns. All the other ranks (the workers) compute
the spectra of their columns on the CPU, one core each, and send them back. Use at most one process per free core.

The output is the same as from synth_muram.py: float32 (n_x, n_y, 4, n_lambda) in kW m^-2 nm^-1 sr^-1, plus a
quick-look figure <output>.png.
'''

import os

# Every process uses one core: the parallelism comes from MPI, not from threads. These have to be set before numpy and
# jax are imported. The workers always run on the CPU, also in the GPU environment.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# All processes run on one machine, so MPI only needs shared memory. Without this, Open MPI first probes every network
# transport, and the start takes ~1 s per process (almost 2 minutes for 90 processes). To run over several machines,
# delete these two lines.
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,sm")

import sys
import time
from enum import IntEnum

import numpy as np
from mpi4py import MPI

import adora_synth as ad          # This also switches JAX to float64, so import it before making any JAX arrays

import jax

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(THIS_DIR)

# ---------------------------------------------------------------------------------

# Settings, the same as in synth_muram.py:

# The lines and the wavelength grid (set in air, in nm). Other choices are in linelists/ (see linelists/README.md).
LINELIST = "fe_6301_6302_mihi.linelist"
WAVES_AIR = np.arange(630.10, 630.30, 0.001)

XS = slice(0, 256)                # x range of the patch
YS = slice(0, 256)                # y range of the patch
ZS = slice(None)                  # Vertical (z) range

GRAIN = 8                         # Columns per task. Small enough that all workers stay busy until the end.

# ---------------------------------------------------------------------------------

# MPI bookkeeping: the messages between the overseer and the workers carry one of these tags.

class tags(IntEnum):
    READY = 0                     # worker -> overseer: give me a task
    START = 1                     # overseer -> worker: here are your columns
    DONE = 2                      # worker -> overseer: here are the spectra
    EXIT = 3                      # both ways: no more work / I have stopped


def overseer_work(cols, n_lambda):
    '''Hands out the columns GRAIN at a time and collects the spectra. Returns (n_columns, 4, n_lambda).'''

    n = cols[0].shape[0]
    task_starts = list(range(0, n, GRAIN))
    next_task = 0
    closed_workers = 0

    I = np.zeros((n, 4, n_lambda), np.float32)

    from tqdm import tqdm
    with tqdm(total=len(task_starts), desc="synth", unit="task", ncols=110) as progress_bar:

        while closed_workers < size - 1:
            data_in = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
            source = status.Get_source()
            tag = status.Get_tag()

            if tag == tags.READY:
                # Send the next group of columns, or tell the worker to stop if there is nothing left
                if next_task < len(task_starts):
                    s = task_starts[next_task]
                    comm.send({"start": s, "cols": [c[s:s + GRAIN] for c in cols]}, dest=source, tag=tags.START)
                    next_task += 1
                else:
                    comm.send(None, dest=source, tag=tags.EXIT)

            elif tag == tags.DONE:
                s = data_in["start"]
                I[s:s + data_in["I"].shape[0]] = data_in["I"]
                progress_bar.update(1)

            elif tag == tags.EXIT:
                closed_workers += 1

    return I


def worker_work(lines, waves, z, refine):
    '''Asks for columns, computes their spectra and sends them back, until the overseer says EXIT.'''

    # The synthesis of GRAIN columns at once. JAX compiles it on the first task (this takes a while); every later task
    # reuses the compiled version, which is why all tasks must have the same shape.
    synth = jax.jit(jax.vmap(lambda *c: ad.stokes(lines, waves, z, *c, refine=refine)))

    while True:
        comm.send(None, dest=0, tag=tags.READY)
        data_in = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)

        if status.Get_tag() == tags.EXIT:
            break

        cols = data_in["cols"]
        m = cols[0].shape[0]
        if m < GRAIN:                                       # the last task can be shorter: repeat its last column
            cols = [np.concatenate([c, np.repeat(c[-1:], GRAIN - m, axis=0)]) for c in cols]

        I = np.asarray(synth(*cols), np.float32)[:m]
        comm.send({"start": data_in["start"], "I": I}, dest=0, tag=tags.DONE)

    comm.send(None, dest=0, tag=tags.EXIT)


# ---------------------------------------------------------------------------------

# Actual script:

comm = MPI.COMM_WORLD             # all the processes started by mpirun
size = comm.size                  # their number
rank = comm.rank                  # which one this is (0 = overseer)
status = MPI.Status()

if size < 2:
    sys.exit("Start this with mpirun -n <processes> (at least 2: one overseer and one worker).")

datapath, iteration = sys.argv[1], int(sys.argv[2])
output = sys.argv[3]
MU = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
PHI = np.radians(float(sys.argv[5])) if len(sys.argv) > 5 else 0.0

# Every process reads the line list itself (it is small); only the overseer reads the cube.
lines = ad.read_linelist(os.path.join(REPO, "linelists", LINELIST), verbose=(rank == 0))
waves = ad.air_to_vac(WAVES_AIR)      # nm

if rank == 0:
    # LOADING THE MURaM CUBE (see synth_muram.py for what comes back)
    atm = ad.muram.read_columns(datapath, iteration, XS, YS, ZS, mu=MU, phi=PHI)
    nx, ny, nz = atm["T"].shape
    z = atm["z"]
    refine = ad.auto_refine(z)
    print(f"{size - 1} workers: {nx} x {ny} columns at mu = {MU}, every layer split into {refine} for the radiative transfer")
else:
    z, refine = None, None

# The workers need the grid along the ray and the refinement (both depend on mu): send them from the overseer
z = comm.bcast(z, root=0)
refine = comm.bcast(refine, root=0)

if rank != 0:
    worker_work(lines, waves, z, refine)

else:
    # SYNTHESIS: the columns as (n_columns, nz) arrays, handed out by the overseer
    cols = [atm[k].reshape(-1, nz) for k in ("T", "Pg", "vz", "b", "gb", "cb")]

    t0 = time.time()
    I = overseer_work(cols, waves.size)
    print(f"{I.shape[0]} columns in {time.time() - t0:.0f} s")

    I = I.reshape(nx, ny, 4, waves.size)
    np.save(output, I)

    # Quick analysis and a figure: mean continuum, contrast, V/Ic map, mean I/Ic spectrum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
