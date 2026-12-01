'''
LTE emissivity and absorption (propagation) matrix of a column at one wavelength.

Continuum: H I bound-free (n = 1..5), H- bound-free and free-free (Gray), with stimulated emission, S = B.
Lines: Zeeman-split Voigt / Faraday-Voigt profiles (mu = 1), LTE populations of any species (stages I-III, Kurucz
partition functions), strength from gf and the lower level:
    kappa = (pi e^2 / m_e c) gf (n_stage / U) exp(-E_low / kT) (1 - exp(-hc / lambda kT)) (lambda^2 / c) phi_lambda.
Units: opacities m^-1, emissivities kW m^-3 nm^-1 sr^-1, wavelengths nm (vacuum).
'''

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

from .constants import C, KB, KB_EV, AMU, A0, E_RYD, H, SAHA, PI_E2_MC, HC_KB_NM, TWOHC2_NM5, DLAMBDA_B, SQRT_PI
from . import atoms


def planck(wave, T):
    '''B_lambda [kW m^-2 nm^-1 sr^-1], wave [nm], T [K].'''
    return TWOHC2_NM5 / (wave ** 5 * jnp.expm1(HC_KB_NM / (wave * T)))


# ---------------------------------------------------------------- Voigt and Faraday-Voigt: H + iF = w(v + ia)
# Humlicek (1982) region I for |v| + a >= 15, otherwise Weideman (1994) with 24 terms.

_WEI24 = (-1.5137461654527820e-10, 4.9048215867870488e-09, 1.3310461806370372e-09, -3.0082822811202271e-08,
          -1.9122258522976932e-08, 1.8738343486619108e-07, 2.5682641346701115e-07, -1.0856475790698251e-06,
          -3.0388931839840047e-06, 4.1394617248575527e-06, 3.0471066083243790e-05, 2.4331415462641969e-05,
          -2.0748431511424456e-04, -7.8166429956142650e-04, -4.9364269012806686e-04, 6.2150063629501763e-03,
          3.3723366855316413e-02, 1.0838723484566792e-01, 2.6549639598807689e-01, 5.3611395357291292e-01,
          9.2570871385886788e-01, 1.3948196733791203e+00, 1.8562864992055408e+00, 2.1978589365315417e+00)


def voigt_hf(a, v):
    L = 4.1195342878142354
    z = a - 1j * v
    reg1 = z * 0.5641896 / (0.5 + z * z)

    rec = 1.0 / (L + z)
    t = (L - z) * rec
    poly = _WEI24[0]
    for c in _WEI24[1:]:
        poly = poly * t + c
    wei = rec * (0.5641896 + 2.0 * rec * poly)

    w = jnp.where(jnp.abs(v) + a >= 15.0, reg1, wei)
    return w.real, w.imag


# ---------------------------------------------------------------- continuum

def _gaunt_bf(wave, n, charge=1.0):
    x = H * C / (wave * 1e-9) / (E_RYD * charge ** 2)
    x3 = x ** (1.0 / 3.0)
    nsqx = 1.0 / (n ** 2 * x)
    return 1.0 + 0.1728 * x3 * (1.0 - 2.0 * nsqx) - 0.0496 * x3 ** 2 * (1.0 - (1.0 - nsqx) * (2.0 / 3.0) * nsqx)


_EPS0 = 8.8541878128e-12
_H_BF_C0 = 32.0 / (3.0 * jnp.sqrt(3.0)) * (1.602176634e-19 / jnp.sqrt(4.0 * jnp.pi * _EPS0)) ** 2 \
    / (9.1093837015e-31 * C) * H / (2.0 * E_RYD)


def h_fractions(T, ne, nhtot):
    '''LTE n_HI, n_HII [m^-3] (ground-state-dominated H I).'''
    s = SAHA * T ** 1.5 * jnp.exp(-E_RYD / (KB * T))
    nhi = nhtot / (1.0 + s / ne)
    return nhi, nhtot - nhi


def continuum_opacity(wave, T, ne, nhtot):
    '''kappa_c [m^-1] at one wavelength [nm]; T, ne, nhtot arrays.'''
    nhi, nhii = h_fractions(T, ne, nhtot)
    stim = -jnp.expm1(-HC_KB_NM / (wave * T))

    h_bf = 0.0
    for n in range(1, 6):
        edge = H * C * n ** 2 / E_RYD * 1e9
        alpha0 = _H_BF_C0 * n * _gaunt_bf(edge, n)
        sigma = jnp.where(wave < edge, alpha0 * _gaunt_bf(wave, n) / _gaunt_bf(edge, n) * (wave / edge) ** 2, 0.0)
        pop = n ** 2 * ne * nhii / (SAHA * T ** 1.5) * jnp.exp(E_RYD / (n ** 2 * KB * T))
        h_bf = h_bf + sigma * pop

    wa = wave * 10.0                                   # Angstrom
    pe = ne * KB * T * 10.0                            # dyn cm^-2
    theta = 5040.0 / T
    nhi_cgs = nhi * 1e-6

    al = 0.1199654 + (-1.18267e-6 + (2.64243e-7 + (-4.40524e-11 + (3.23992e-15 + (-1.39568e-19 + 2.78701e-24 * wa)
                                                                                   * wa) * wa) * wa) * wa) * wa
    hm_bf = jnp.where((wave > 150.0) & (wave < 1605.0),
                      4.158e-10 * al * 1e-17 * pe * theta ** 2.5 * 10.0 ** (0.754 * theta) * nhi_cgs, 0.0) * 1e2

    x1 = jnp.log10(wa)
    f0 = -2.2763 - 1.6850 * x1 + 0.76661 * x1 ** 2 - 0.0533464 * x1 ** 3
    f1 = 15.2827 - 9.2846 * x1 + 1.99381 * x1 ** 2 - 0.142631 * x1 ** 3
    f2 = -197.789 + 190.266 * x1 - 67.9775 * x1 ** 2 + 10.6913 * x1 ** 3 - 0.625151 * x1 ** 4
    lt = jnp.log10(theta)
    hm_ff = jnp.where((wave > 260.0) & (wave < 11390.0),
                      1e-26 * pe * 10.0 ** (f0 + f1 * lt + f2 * lt ** 2) * nhi_cgs, 0.0) * 1e2

    return (h_bf + hm_bf) * stim + hm_ff


# ---------------------------------------------------------------- lines

def line_params(lines, T, ne, nhtot, vz, vturb):
    '''
    Wavelength-independent line quantities, each (n_lines, nz):
    k0 [m^-1 nm] (kappa = k0 * profile [nm^-1]), Doppler width [nm], damping a, line centre [nm] (vz > 0 = blueshift).
    '''
    nhi, _ = h_fractions(T, ne, nhtot)
    f, lnU = atoms.stage_fractions(lines.lnU, lines.ip, T, ne)                       # (nl, 3, nz)
    idx = jnp.arange(lines.stage.shape[0])
    f_s = f[idx, lines.stage]
    lnU_s = lnU[idx, lines.stage]

    lam = lines.lam0[:, None]
    n_over_u = lines.abund[:, None] * nhtot[None] * f_s * jnp.exp(-lnU_s - lines.e_low[:, None] / (KB_EV * T[None]))
    stim = -jnp.expm1(-HC_KB_NM / (lam * T[None]))
    k0 = PI_E2_MC * 10.0 ** lines.loggf[:, None] * n_over_u * stim * (lam * 1e-9) ** 2 / C * 1e9

    dlD = lam * jnp.sqrt(2.0 * KB * T[None] / (lines.mass[:, None] * AMU) + vturb[None] ** 2) / C

    t4 = T[None] / 1.0e4
    g_rad = 10.0 ** lines.log_grad[:, None]
    g_stark = 10.0 ** lines.log_gs[:, None] * ne[None] * t4 ** (1.0 / 6.0)
    g_vdw_k = 10.0 ** lines.log_gw[:, None] * t4 ** 0.3 * nhi[None]

    mu = AMU / (1.0 / 1.008 + 1.0 / lines.mass[:, None])                             # H - perturber reduced mass
    vbar = jnp.sqrt(8.0 * KB * T[None] / (jnp.pi * mu))
    sig = jnp.where(lines.abo, lines.abo_sigma, 100.0)[:, None]
    alp = jnp.where(lines.abo, lines.abo_alpha, 0.25)[:, None]
    cs = 2.0 * A0 ** 2 * sig * (4.0 / jnp.pi) ** (alp / 2.0) * jnp.exp(gammaln(2.0 - alp / 2.0))
    g_vdw_abo = cs * 1.0e4 * (vbar / 1.0e4) ** (1.0 - alp) * nhi[None]

    gamma = g_rad + g_stark + jnp.where(lines.abo[:, None], g_vdw_abo, g_vdw_k)
    a = gamma * (lam * 1e-9) ** 2 / (4.0 * jnp.pi * C * dlD * 1e-9)
    lam_c = lam * (1.0 - vz[None] / C)

    return k0, dlD, a, lam_c


def stokes_opacity(lines, lp, wave, T, ne, nhtot, b, gb, cb):
    '''
    Emissivity (nz, 4) and propagation-matrix elements (nz, 7) = (eta_I, eta_Q, eta_U, eta_V, rho_Q, rho_U, rho_V)
    at one wavelength. lp = line_params(...). b [T], gb inclination to the LOS, cb azimuth [rad]. mu = 1 only.
    '''
    k0, dlD, a, lam_c = lp
    v = (wave - lam_c) / dlD                                                           # (nl, nz)
    v_b = DLAMBDA_B * lines.lam0[:, None] ** 2 * b[None] / dlD

    vc = v[:, None, :] - lines.z_shift[:, :, None] * v_b[:, None, :]                  # (nl, nc, nz)
    hv, fv = voigt_hf(a[:, None, :], vc)
    onehot = jax.nn.one_hot(lines.z_alpha + 1, 3) * lines.z_strength[..., None]      # (nl, nc, 3): sigma_b, pi, sigma_r
    ch = jnp.einsum("lck,lcz->lkz", onehot, hv)
    cf = jnp.einsum("lck,lcz->lkz", onehot, fv)

    cosg = jnp.cos(gb)[None]
    sin2g = 1.0 - cosg ** 2
    c2x = jnp.cos(2.0 * cb)[None]
    s2x = jnp.sin(2.0 * cb)[None]
    norm = k0 / (SQRT_PI * dlD)                                                        # m^-1 per unit H

    sig_h = ch[:, 0] + ch[:, 2]
    del_h = 0.5 * ch[:, 1] - 0.25 * sig_h
    sig_f = cf[:, 0] + cf[:, 2]
    del_f = 0.5 * cf[:, 1] - 0.25 * sig_f

    chi = jnp.stack([(del_h * sin2g + 0.5 * sig_h),
                     del_h * sin2g * c2x,
                     del_h * sin2g * s2x,
                     0.5 * (ch[:, 2] - ch[:, 0]) * cosg,
                     del_f * sin2g * c2x,
                     del_f * sin2g * s2x,
                     0.5 * (cf[:, 2] - cf[:, 0]) * cosg], axis=-1)                     # (nl, nz, 7)
    chi = jnp.sum(norm[..., None] * chi, axis=0)                                        # (nz, 7)

    B = planck(wave, T)
    kc = continuum_opacity(wave, T, ne, nhtot)
    eta = chi[:, :4] * B[:, None]
    eta = eta.at[:, 0].add(kc * B)
    chi = chi.at[:, 0].add(kc)
    return eta, chi
