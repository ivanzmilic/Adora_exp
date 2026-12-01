'''
Synthesis: 1.5D, LTE, column by column. Each column is integrated along its own z, so a column of an inclined ray
(muram.read_columns with mu < 1: z = path length, vz = line-of-sight velocity) works the same way as a vertical one.

Inputs per column, SI, index 0 = deepest point, on any (also non-uniform) height grid z [m, increasing upward]:
    T [K], Pg [Pa], vz [m/s, line of sight, > 0 = towards the observer = blueshift], b [T], gb [rad, inclination to the LOS],
    cb [rad, azimuth], vturb [m/s, optional].
Each layer can be split into `refine` sublayers before the radiative transfer (T, vz, vturb and the Cartesian field
components linear in height, Pg log-linear): the first-order solver needs RT layers of a few km at most (16 km MURaM
grid: x4 gives 0.45 % rms / 1.3 % max of I_c, x8 0.09 % / 0.27 %).
Then (T, Pg) -> (n_e, n_Htot) with eos.ne_nh, opacities, and the DELO-linear solver with I(bottom) = B(T[0]).
Output: Stokes (4, n_lambda) in kW m^-2 nm^-1 sr^-1. Everything is differentiable (jax.grad / jacrev) and jit-able.
'''

import numpy as np
import jax
import jax.numpy as jnp

from . import eos
from .opacity import line_params, stokes_opacity, planck
from .solver import delo_linear


def refine_column(a, r, log=False):
    '''(nz,) -> (r (nz - 1) + 1,): r - 1 points inserted in every layer, linear (or log-linear) in height.'''
    if r == 1:
        return a
    f = jnp.arange(r) / r
    x = jnp.log(a) if log else a
    x = jnp.concatenate([(x[:-1, None] * (1.0 - f) + x[1:, None] * f).reshape(-1), x[-1:]])
    return jnp.exp(x) if log else x


def refine_field(b, gb, cb, r):
    '''Refine the field as Cartesian components and convert back; derivatives stay finite for b -> 0.'''
    if r == 1:
        return b, gb, cb
    bl = refine_column(b * jnp.cos(gb), r)
    b1 = refine_column(b * jnp.sin(gb) * jnp.cos(cb), r)
    b2 = refine_column(b * jnp.sin(gb) * jnp.sin(cb), r)
    bt2 = b1 * b1 + b2 * b2
    has_t = bt2 > 0.0
    tiny = 1e-40
    return (jnp.sqrt(bl * bl + bt2 + tiny),
            jnp.arctan2(jnp.sqrt(bt2 + tiny), bl),
            jnp.arctan2(jnp.where(has_t, b2, 0.0), jnp.where(has_t, b1, 1.0)))


def stokes_ne(lines, waves, z, T, ne, nh, vz, vturb, b, gb, cb):
    '''Stokes (4, n_lambda) of one column given n_e and n_Htot directly (no EOS, no refinement).'''
    dz = jnp.concatenate([jnp.zeros(1), jnp.diff(z)])
    lp = line_params(lines, T, ne, nh, vz, vturb)

    def one(w):
        emis, opac = stokes_opacity(lines, lp, w, T, ne, nh, b, gb, cb)
        I0 = jnp.array([planck(w, T[0]), 0.0, 0.0, 0.0])
        return delo_linear(dz, I0, emis, opac)

    return jax.vmap(one, out_axes=1)(waves)


def stokes(lines, waves, z, T, Pg, vz, b, gb, cb, vturb=None, refine=1):
    '''Stokes (4, n_lambda) of one column from (T, Pg, ...) on its own grid z; see the module docstring.'''
    if vturb is None:
        vturb = jnp.zeros_like(T)
    z = refine_column(z, refine)
    T = refine_column(T, refine)
    Pg = refine_column(Pg, refine, log=True)
    vz = refine_column(vz, refine)
    vturb = refine_column(vturb, refine)
    b, gb, cb = refine_field(b, gb, cb, refine)
    ne, nh = eos.ne_nh(T, Pg)
    return stokes_ne(lines, waves, z, T, ne, nh, vz, vturb, b, gb, cb)


def auto_refine(z, max_km=4.0):
    '''Refinement factor that makes every RT layer <= max_km.'''
    return max(1, int(np.ceil(np.max(np.diff(np.asarray(z))) / 1e3 / max_km)))


def synth_columns(lines, waves, z, T, Pg, vz, b, gb, cb, vturb=None, refine=1, batch=256, progress=True):
    '''
    Many columns on one shared grid z: T, Pg, ... are (n_col, nz) numpy arrays (kept on the host). Columns go to the
    GPU `batch` at a time (the last batch is padded, so there is one compilation). Returns float32 numpy (n_col, 4, n_lambda).
    Peak GPU memory ~ 0.7 kB x batch x n_lambda x n_RT_layers (n_RT_layers = refine (nz - 1) + 1) for the 630 nm pair
    (measured: batch 128, 201 wavelengths, 481 layers -> 8.4 GB).
    '''
    cols = [T, Pg, vz, b, gb, cb] + ([] if vturb is None else [vturb])
    fn = jax.jit(jax.vmap(lambda *c: stokes(lines, waves, z, *c[:6], vturb=c[6] if len(c) > 6 else None, refine=refine)))

    n = T.shape[0]
    starts = range(0, n, batch)
    if progress:
        try:
            from tqdm import tqdm
            starts = tqdm(starts, desc="synth", unit="batch")
        except ImportError:
            pass

    out = []
    for s in starts:
        sub = [np.asarray(a[s:s + batch], np.float64) for a in cols]
        m = sub[0].shape[0]
        if m < batch:
            sub = [np.concatenate([a, np.repeat(a[-1:], batch - m, axis=0)]) for a in sub]
        out.append(np.asarray(fn(*sub), np.float32)[:m])
    return np.concatenate(out)
