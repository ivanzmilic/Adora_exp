'''
Atomic data for Z = 1..92 (data/atoms.npz, from the Kurucz partition-function tables as distributed with RH /
Lightweaver; see tools/make_data.py): mass, abundance, ionization potentials, ln U(T) for stages I-III.
'''

import os

import numpy as np
import jax
import jax.numpy as jnp

from .constants import SAHA, KB_EV

_D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "atoms.npz"))

MASS = _D["mass"]                # (92,) amu
ABUND = _D["abund"]              # (92,) n_el / n_H
IP = _D["ip"]                    # (92, 2) eV: I -> II, II -> III (1000 if the stage does not exist)
LNU = _D["lnU"]                  # (92, 3, n_T) ln partition function of stages I, II, III
TPF = _D["tpf"]                  # (n_T,) K, 1000 - 100 000 K


def lnU_at(lnU_tab, T):
    '''lnU_tab (..., n_T), T (nz,) -> (..., nz), linear in T (as RH / Lightweaver); constant outside 1000 - 100 000 K.'''
    flat = lnU_tab.reshape(-1, lnU_tab.shape[-1])
    out = jax.vmap(lambda row: jnp.interp(T, jnp.asarray(TPF), row))(flat)
    return out.reshape(lnU_tab.shape[:-1] + T.shape)


def stage_fractions(lnU_tab, ip, T, ne):
    '''
    LTE ionization balance over stages I-III.
    lnU_tab (n, 3, n_T), ip (n, 2) eV, T and ne (nz,) -> fractions (n, 3, nz) and ln U (n, 3, nz).
    '''
    lnU = lnU_at(lnU_tab, T)
    kT = KB_EV * T
    phi = SAHA * T ** 1.5 / ne

    r1 = 2.0 * jnp.exp(lnU[:, 1] - lnU[:, 0]) * phi * jnp.exp(-ip[:, 0:1] / kT)
    r2 = 2.0 * jnp.exp(lnU[:, 2] - lnU[:, 1]) * phi * jnp.exp(-ip[:, 1:2] / kT)
    f0 = 1.0 / (1.0 + r1 + r1 * r2)

    return jnp.stack([f0, f0 * r1, f0 * r1 * r2], axis=1), lnU
