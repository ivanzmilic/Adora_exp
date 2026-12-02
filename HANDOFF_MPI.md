# Hand-off: MPI synthesis on many CPU cores (2026-12-02)

Goal: run the MURaM synthesis (`adora_synth`) on most cores of a CPU machine, as a CPU alternative to the GPU.

## State

All of this is **uncommitted** in `/home/milic/codes/Adora` (branch `main`, on top of `58be7e4`). To run it on
another machine, commit and push `main`, or copy these files across:

| file | change |
|---|---|
| `examples/synth_muram_mpi.py` | **new**: MPI version of `synth_muram.py` (overseer/worker, same pattern as `offlimb_3D_modeling/mpi_synt_cube_simple.py`) |
| `environment-cpu.yml`, `environment-gpu.yml` | add `openmpi=5.0.11` and `mpi4py=4.1.2` (conda-forge), so `mpirun` comes with the environment |
| `examples/synth_muram.py` | Ivan's own edits to the comments, step = 1, batch = 16 (not related to MPI) |

## How to run

```
conda env create -f environment-cpu.yml        # or, in an existing env: conda install -c conda-forge openmpi=5.0.11 mpi4py=4.1.2
conda activate adora-cpu
cd examples
mpirun -n 91 python synth_muram_mpi.py <MURaM folder> 0 stokes.npy          # 1 overseer + 90 workers, mu = 1
mpirun -n 91 python synth_muram_mpi.py <MURaM folder> 0 stokes_mu05.npy 0.5
```

Rank 0 reads the cube and hands out 8 columns at a time (`GRAIN`); the workers synthesize on the CPU, one core each.
The patch, lines and wavelengths are set at the top of the script (default: 256 × 256 columns, Fe I 630 pair).
Output and figure are the same as from `synth_muram.py`. Use at most one process per **free physical** core.

## Results on colin (2 × 48 cores, 192 hyperthreads; other jobs used 20–70 cores during the tests)

| run | 256 × 256 columns, mu = 1 |
|---|---|
| H100 GPU, `synth_muram.py` | 41 s synthesis, 65 s total |
| MPI, 90 workers | 170 s synthesis, **181 s total** (2.6 ms/column) |
| one process, all cores via JAX threads (old CPU default) | ~58 ms/column, ~1 h (only ~10 cores busy) |

The MPI result agrees with the GPU result to 6 × 10⁻⁸ of I_c. With 32 workers: 4096 columns in 30 s.

## What was learnt (keep these in the script)

1. **Compile once per worker.** `ad.synth_columns` builds a new `jax.jit` on every call, so calling it per task
   recompiled every time (3× slower). The worker now jits `ad.stokes` once and pads the last task to `GRAIN` columns.
2. **Open MPI 5 starts slowly** when it probes network transports: ~1 s per process, 108 s for 91 processes before any
   work. The script sets `OMPI_MCA_pml=ob1` and `OMPI_MCA_btl=self,sm` (shared memory only): 16 processes start in
   0.7 s instead of 17.5 s. **On several machines (or with a non-Open-MPI library) delete those two lines.**
3. **One thread per process**: `JAX_PLATFORMS=cpu`, `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
   intra_op_parallelism_threads=1`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, set before importing numpy and jax.
4. **What did not work**: many JAX CPU devices (`jax_num_cpu_devices` + sharding the batch) was slower than one device
   (294 vs 51 ms/column with 16 devices) and crashed at ≥ 96 devices (OpenBLAS / malloc). `mpirun --bind-to core`
   made no difference. A bigger batch in one process only uses ~10–13 cores and a lot of memory.

## Open points / next steps on the new machine

- Per worker it was 128 ms/column with 32 workers but 234 ms/column with 90: probably the other jobs and hyperthread
  sharing on colin. Check the scaling (e.g. 16, 32, 64, all physical cores) on a quiet machine.
- The 160-worker run (hyperthreads) was stopped before it gave a number.
- Each worker compiles for ~5–10 s at the start; small patches are dominated by that.
- Memory: the largest process (the overseer, holding the patch and the result) peaked at 1.4 GB; a worker took ~0.3 GB
  during compilation (not measured at the end).
- Then: commit `synth_muram_mpi.py` + the env files, and add a CPU/MPI line to the speed table and Quick start of `README.md`.
- If the other machine has no `/dat/milic/3D/3D_full_subdomain`, copy one snapshot (iteration 0: `Header_Sub.000000` and
  `subdomain_{1,2,3,5,6,7,8,9}.000000`) or point the script at another MURaM folder.
