'''
Process-pool version of synth_muram.py: the same synthesis, spread over all free CPU cores of one machine, with
Python's own multiprocessing. Nothing besides the CPU environment is needed (no MPI, no GPU).

Usage:
    python synth_muram_pool.py <snapshot folder> <iteration> <output.npy> [mu] [phi in degrees] [--workers N] [--refine N]
    e.g. python synth_muram_pool.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy
         python synth_muram_pool.py /dat/milic/3D/3D_full_subdomain 0 stokes_mu05.npy 0.5
         python synth_muram_pool.py /dat/milic/3D/3D_full_subdomain 0 stokes.npy --workers 32
         python synth_muram_pool.py /dat/milic/3D/3D_full_subdomain 0 stokes_native.npy --refine 1

How it works. The main process reads the cube and hands out small groups of columns (GRAIN) to the workers. Every
worker runs on one physical core of its own and computes its columns with JAX on that core. By default the script
first looks at how busy every core is (for 1 s) and starts one worker on each free physical core, so on a shared
machine it does not land on cores that other jobs are using. --workers N sets the number of workers instead (they
still go to the least busy cores).

--refine N splits every MURaM layer into N sub-layers for the radiative transfer. By default the script picks the
smallest N that makes every sub-layer along the ray at most 4 km thick (ad.auto_refine; for 16 km cells N = 4 at mu = 1
and 8 at mu = 0.5). The cost grows roughly in proportion to N. --refine 1 (the native grid) is fine for quick looks,
but the formal solver is not converged on 16-20 km cells in the cores of strong lines.

Why not one JAX process on all cores? On a CPU, JAX/XLA only parallelises inside each operation, and the synthesis is a
long chain of small operations (the formal solver steps through ~480 layers), so one process keeps only ~10 cores busy
whatever the machine. Separate single-core processes have no such limit: on a 2 x 64-core AMD EPYC 7742, 127 workers
compute the 256 x 256 patch in ~3.3 min (3.0 ms/column), against ~80 ms/column for one JAX process.
Use one worker per physical core: hyperthreads did not make it faster.

The output is the same as from synth_muram.py: float32 (n_x, n_y, 4, n_lambda) in kW m^-2 nm^-1 sr^-1, plus a
quick-look figure <output>.png.

Pinning the workers to cores needs Linux (os.sched_setaffinity). On other systems the workers are not pinned.
'''

import os

# Must be set before numpy and JAX are imported, also in the workers (they inherit it): run on the CPU, also in the GPU
# environment, and keep numpy's own libraries to one thread.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import argparse
import multiprocessing as mp

import numpy as np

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

# Choosing the cores (Linux)


def cpu_list(text):
    '''"0,128" or "0-3,8" -> [0, 128] or [0, 1, 2, 3, 8]'''
    cpus = []
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def cpu_busy(seconds=1.0):
    '''Fraction of the time every logical CPU was busy during the next `seconds` (from /proc/stat).'''

    def snapshot():
        out = {}
        for line in open("/proc/stat"):
            if line.startswith("cpu") and line[3].isdigit():
                f = line.split()
                v = [int(x) for x in f[1:]]
                idle = v[3] + v[4]                              # idle + iowait
                out[int(f[0][3:])] = (sum(v) - idle, sum(v))
        return out

    a = snapshot()
    time.sleep(seconds)
    b = snapshot()
    return {c: (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in a}


def pick_cores(n_workers=None):
    '''
    The physical cores for the workers, each as the set of its logical CPUs (hyperthreads), least busy first.
    Only CPUs this process may use count (so taskset / cgroup limits are respected). Without n_workers: all free cores
    (less than half a CPU busy) minus one, which is left for the main process.
    '''
    allowed = os.sched_getaffinity(0)

    cores = {}
    for c in sorted(allowed):
        siblings = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read()
        key = tuple(sorted(set(cpu_list(siblings)) & allowed))
        cores[key] = True

    busy = cpu_busy()
    load = {core: sum(busy.get(c, 0.0) for c in core) for core in cores}
    ranked = sorted(cores, key=lambda core: load[core])

    if n_workers is None:
        free = [core for core in ranked if load[core] < 0.5]
        n_workers = max(1, len(free) - 1)

    if n_workers > len(ranked):
        print(f"Only {len(ranked)} physical cores: using {len(ranked)} workers instead of {n_workers}.")
        n_workers = len(ranked)

    return [set(core) for core in ranked[:n_workers]], len(ranked)


# ---------------------------------------------------------------------------------

# The workers. Every worker runs init() once, and then work() for every task it gets.

WORKER = {}


def init(core_queue, z, refine):
    # Pin this worker to its core BEFORE JAX starts: XLA sizes its thread pool from the CPUs a process may use, so a
    # pinned worker stays on its own core (and does not open hundreds of threads).
    cores = core_queue.get()
    if cores is not None:
        os.sched_setaffinity(0, cores)

    import adora_synth as ad      # This also switches JAX to float64
    import jax

    lines = ad.read_linelist(os.path.join(REPO, "linelists", LINELIST), verbose=False)
    waves = ad.air_to_vac(WAVES_AIR)

    # The synthesis of GRAIN columns at once. JAX compiles it on the first task (this takes a while); every later task
    # reuses the compiled version, which is why all tasks must have the same shape.
    WORKER["synth"] = jax.jit(jax.vmap(lambda *c: ad.stokes(lines, waves, z, *c, refine=refine)))


def work(task):
    start, cols = task
    m = cols[0].shape[0]
    if m < GRAIN:                                           # the last task can be shorter: repeat its last column
        cols = [np.concatenate([c, np.repeat(c[-1:], GRAIN - m, axis=0)]) for c in cols]
    return start, np.asarray(WORKER["synth"](*cols), np.float32)[:m]


# ---------------------------------------------------------------------------------

# Actual script. Everything below runs only in the main process (the workers import this file too, but skip this part).

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="MURaM Stokes synthesis on all free CPU cores (process pool).")
    parser.add_argument("datapath", help="MURaM snapshot folder")
    parser.add_argument("iteration", type=int)
    parser.add_argument("output", help="output .npy file (a quick-look .png is written next to it)")
    parser.add_argument("mu", type=float, nargs="?", default=1.0)
    parser.add_argument("phi", type=float, nargs="?", default=0.0, help="azimuth in degrees")
    parser.add_argument("--workers", type=int, default=None, help="number of workers (default: one per free core)")
    parser.add_argument("--refine", type=int, default=None,
                        help="sub-layers per MURaM layer (default: automatic, sub-layers of at most 4 km along the ray)")
    args = parser.parse_args()

    t_start = time.time()

    import adora_synth as ad

    # LOADING THE MURaM CUBE (see synth_muram.py for what comes back)
    atm = ad.muram.read_columns(args.datapath, args.iteration, XS, YS, ZS, mu=args.mu, phi=np.radians(args.phi))
    nx, ny, nz = atm["T"].shape
    z = atm["z"]
    refine = args.refine if args.refine is not None else ad.auto_refine(z)
    if refine < 1:
        parser.error("--refine must be at least 1")
    waves = ad.air_to_vac(WAVES_AIR)
    ad.read_linelist(os.path.join(REPO, "linelists", LINELIST), verbose=True)

    # CHOOSING THE CORES: one worker per free physical core (Linux), otherwise no pinning
    if hasattr(os, "sched_setaffinity") and os.path.exists("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list"):
        core_sets, n_cores = pick_cores(args.workers)
        n_workers = len(core_sets)
        print(f"{n_workers} workers, each on its own physical core ({n_cores} physical cores on this machine)")
    else:
        n_workers = args.workers or max(1, (os.cpu_count() or 2) // 2 - 1)
        core_sets = [None] * n_workers
        print(f"{n_workers} workers (not pinned to cores on this system)")

    print(f"{nx} x {ny} columns at mu = {args.mu}, every layer split into {refine} for the radiative transfer")

    # SYNTHESIS: the columns as (n_columns, nz) arrays, GRAIN at a time, to whichever worker is free
    cols = [atm[k].reshape(-1, nz) for k in ("T", "Pg", "vz", "b", "gb", "cb")]
    n_col = cols[0].shape[0]
    tasks = ((s, [c[s:s + GRAIN] for c in cols]) for s in range(0, n_col, GRAIN))

    ctx = mp.get_context("spawn")             # a fresh Python per worker: JAX does not survive a fork
    core_queue = ctx.Queue()
    for cores in core_sets:
        core_queue.put(cores)

    I = np.zeros((n_col, 4, waves.size), np.float32)

    from tqdm import tqdm

    t0 = time.time()
    with ctx.Pool(n_workers, initializer=init, initargs=(core_queue, z, refine)) as pool:
        with tqdm(total=-(-n_col // GRAIN), desc="synth", unit="task", ncols=110) as progress_bar:
            for start, spectra in pool.imap_unordered(work, tasks, chunksize=1):
                I[start:start + spectra.shape[0]] = spectra
                progress_bar.update(1)

    print(f"{n_col} columns in {time.time() - t0:.0f} s (including the start and compilation of the workers), "
          f"{time.time() - t_start:.0f} s in total")

    I = I.reshape(nx, ny, 4, waves.size)
    np.save(args.output, I)

    # Quick analysis and a figure: mean continuum, contrast, V/Ic map, mean I/Ic spectrum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ic = I[:, :, 0, 0]
    print(f"mean continuum {Ic.mean():.3f}, contrast {Ic.std() / Ic.mean() * 100:.1f} %, all finite: {np.isfinite(I).all()}")

    w0 = np.round(waves.mean(), 1)        # reference wavelength for the plot axis

    fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")

    axs[0].imshow(Ic.T, origin="lower", cmap="gray")
    axs[0].set(title=f"continuum intensity, mu = {args.mu}", xlabel="x [cells]", ylabel="y [cells]")

    v = (I[:, :, 3].sum(axis=-1) / Ic).T
    m = np.abs(v).max()
    axs[1].imshow(v, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m)
    axs[1].set(title="V summed over wavelength / I_c", xlabel="x [cells]")

    axs[2].plot((waves - w0) * 1e3, (I[:, :, 0] / Ic[..., None]).mean(axis=(0, 1)), color="k")
    axs[2].set(title="mean I / I_c", xlabel=f"vacuum wavelength - {w0} nm [pm]")

    fig.savefig(os.path.splitext(args.output)[0] + ".png", dpi=110)
    print("saved", os.path.splitext(args.output)[0] + ".png")
