'''
Equation of state: (T, Pg) -> (n_e, n_Htot), differentiable.

Inside its training box (T >= 3000 K, 1e-3 <= Pg <= 1e7 dyn cm^-2) a small MLP gives the electron pressure
(log10 Pe from log10 T, log10 Pg; trained on the Wittmann LTE EOS, ~0.4 % accuracy). Outside the box, where the MLP
extrapolates badly (n_e off by x1e2-1e4 at 2200-2500 K), the electron density comes from the LTE Saha charge balance
over Z = 1..30, stages I-III (agrees with the MLP to 1-3 % in the box, 0.4 % at 3000 K).
n_Htot = (Pg - n_e k T) / (k T sum_A) in both cases.

The Saha n_e is found by bisection; its derivative comes from the implicit-function theorem (custom_jvp), since the
derivative of the bisection itself is wrong.
'''

import os

import numpy as np
import jax
import jax.numpy as jnp

from .constants import KB, SAHA, KB_EV
from . import atoms

_P = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eos_pg.npz"), allow_pickle=True)

MLP = {"B": jnp.asarray(_P["B"]) if int(_P["has_B"]) else None,
       "layers": [(jnp.asarray(_P[f"W{i}"]), jnp.asarray(_P[f"b{i}"])) for i in range(int(_P["n_layers"]))]}
XMIN = jnp.asarray(_P["xmin"])                 # log10 T [K], log10 Pg [dyn cm^-2]
XMAX = jnp.asarray(_P["xmax"])
YMEAN = float(_P["ymean"])
YSTD = float(_P["ystd"])
SUM_A = float(_P["sum_a"])                      # sum_el n_el / n_H of the EOS composition

PA_TO_CGS = 10.0
SAHA_Z = np.arange(30)                          # elements in the Saha charge balance: Z = 1..30


# ---------------------------------------------------------------- MLP

def _mlp(x):
    h = x
    if MLP["B"] is not None:                    # random Fourier features
        proj = 2.0 * jnp.pi * (x @ MLP["B"])
        h = jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=-1)
    for W, b in MLP["layers"][:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = MLP["layers"][-1]
    return (h @ W + b)[..., 0]


def _lx(T, Pg):
    return jnp.stack([jnp.log10(T), jnp.log10(Pg * PA_TO_CGS)], axis=-1)


def ne_mlp(T, Pg):
    '''n_e [m^-3] from the MLP (valid inside its box only).'''
    xn = 2.0 * (_lx(T, Pg) - XMIN) / (XMAX - XMIN) - 1.0
    pe = 10.0 ** (_mlp(xn) * YSTD + YMEAN) / PA_TO_CGS
    return pe / (KB * T)


def in_box(T, Pg):
    lx = _lx(T, Pg)
    return jnp.all((lx >= XMIN) & (lx <= XMAX), axis=-1)


# ---------------------------------------------------------------- LTE Saha charge balance

_LNU = jnp.asarray(atoms.LNU[SAHA_Z])
_IP = jnp.asarray(atoms.IP[SAHA_Z])
_A = jnp.asarray(atoms.ABUND[SAHA_Z])


def electrons_per_h(T, ne):
    '''Free electrons per H nucleus at given T, n_e (nz,).'''
    f, _ = atoms.stage_fractions(_LNU, _IP, T, ne)            # (30, 3, nz)
    return jnp.sum(_A[:, None] * (f[:, 1] + 2.0 * f[:, 2]), axis=0)


def _ne_bisect(T, Pg, n_iter=70):
    ntot = Pg / (KB * T)
    lo = jnp.full_like(T, np.log(1e3))
    hi = jnp.log(0.5 * ntot)

    def body(i, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        ne = jnp.exp(mid)
        f = (ntot - ne) / SUM_A * electrons_per_h(T, ne) - ne
        return jnp.where(f > 0, mid, lo), jnp.where(f > 0, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_iter, body, (lo, hi))
    return jnp.exp(0.5 * (lo + hi))


@jax.custom_jvp
def ne_saha(T, Pg):
    '''n_e [m^-3] from the LTE charge balance, T and Pg arrays (nz,).'''
    return _ne_bisect(T, Pg)


@ne_saha.defjvp
def _ne_saha_jvp(primals, tangents):
    T, Pg = primals
    dT, dPg = tangents
    ne = ne_saha(T, Pg)
    lne = jnp.log(ne)

    def residual(lne, T, Pg):
        ne = jnp.exp(lne)
        return (Pg / (KB * T) - ne) / SUM_A * electrons_per_h(T, ne) - ne

    _, F_l = jax.jvp(lambda l: residual(l, T, Pg), (lne,), (jnp.ones_like(lne),))     # depth points are independent
    _, F_x = jax.jvp(lambda t, p: residual(lne, t, p), (T, Pg), (dT, dPg))
    return ne, -ne * F_x / F_l


# ---------------------------------------------------------------- the EOS

def ne_nh(T, Pg):
    '''(n_e, n_Htot) [m^-3] from T [K], Pg [Pa], arrays (nz,): MLP inside its box, LTE Saha outside.'''
    ne = jnp.where(in_box(T, Pg), ne_mlp(T, Pg), ne_saha(T, Pg))
    nh = (Pg / (KB * T) - ne) / SUM_A
    return ne, nh


def pg_from_ne_nh(T, ne, nh):
    '''Ideal-gas Pg [Pa] for a model given as (T, n_e, n_Htot), with the EOS composition.'''
    return (nh * SUM_A + ne) * KB * T
