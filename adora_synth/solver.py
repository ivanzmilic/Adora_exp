'''
Polarized formal solver: first-order (piecewise-linear source) short characteristics, DELO-linear form
(Janett et al. 2017, linear weights of Olson & Kunasz 1987). Vertical ray, from the bottom (index 0) to the top.
'''

import jax.numpy as jnp
from jax.lax import fori_loop


def _K(o):
    eI, eQ, eU, eV, rQ, rU, rV = o
    return jnp.array([[eI, eQ, eU, eV],
                      [eQ, eI, rV, -rU],
                      [eU, -rV, eI, rQ],
                      [eV, rU, -rQ, eI]])


def delo_linear(dz, I_bottom, emis, opac):
    '''
    dz (nz,) [m], dz[k] = z[k] - z[k-1] (dz[0] unused); I_bottom (4,); emis (nz, 4); opac (nz, 7) [m^-1].
    Returns the emergent Stokes vector (4,).
    '''
    eye = jnp.eye(4)

    def step(i, I):
        Km = _K(opac[i - 1])
        K = _K(opac[i])
        dtau = 0.5 * (opac[i, 0] + opac[i - 1, 0]) * dz[i]

        E = jnp.exp(-dtau)
        w0 = -jnp.expm1(-dtau)
        w1 = w0 - dtau * E
        small = dtau < 1e-3                                       # Taylor series below 1e-3: no 0/0 in value or gradient
        safe = jnp.where(small, 1.0, dtau)
        psi_a = jnp.where(small, 0.5 * dtau - dtau ** 2 / 3.0 + dtau ** 3 / 8.0, w1 / safe)
        psi_b = jnp.where(small, 0.5 * dtau - dtau ** 2 / 6.0 + dtau ** 3 / 24.0, w0 - w1 / safe)

        lhs = eye + psi_b * (K / K[0, 0] - eye)
        rhs = (E * eye - psi_a * (Km / Km[0, 0] - eye)) @ I + psi_a * emis[i - 1] / Km[0, 0] + psi_b * emis[i] / K[0, 0]
        return jnp.linalg.solve(lhs, rhs)

    return fori_loop(1, dz.shape[0], step, I_bottom)
