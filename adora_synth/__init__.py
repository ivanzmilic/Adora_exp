'''
adora_synth: differentiable LTE polarized line synthesis (JAX), 1.5D. Inclined rays (mu < 1) through muram.read_columns.

    import adora_synth as ad
    lines = ad.read_linelist("linelists/fe_6301_6302_mihi.linelist")
    I = ad.stokes(lines, waves_nm, z, T, Pg, vz, b, gb, cb, refine=4)          # one column -> (4, n_lambda)
    I = ad.synth_columns(lines, waves_nm, z, T, Pg, vz, b, gb, cb, refine=4)   # (n_col, nz) arrays -> (n_col, 4, n_lambda)

Runs in float64 (enabled here; float32 gives NaN in the continuum). Import this before creating any JAX array.
'''

__version__ = "0.1.0"

import jax

jax.config.update("jax_enable_x64", True)

from .linelist import read_linelist, air_to_vac, abo_cross_section, n_star, Lines
from .eos import ne_nh, pg_from_ne_nh
from .synth import stokes, stokes_ne, synth_columns, refine_column, auto_refine
from .opacity import planck
from . import muram
