'''
Line list: Kurucz format (http://kurucz.harvard.edu/linelists/), one line per row, wavelengths in nm (air above 200 nm).

Columns used: wavelength, log gf, species (e.g. 26.00 = Fe I), energies [cm^-1], J and term labels of both levels
(LS coupling, e.g. "z5P"), log gamma_rad, log gamma_Stark / n_e, log gamma_vdW / n_H (cgs, at 10^4 K), and the
hyperfine / isotope log gf fractions if present (added to log gf).

Damping:
  * radiative: Kurucz value, or the classical one where the field is 0;
  * quadratic Stark: Kurucz value (log -5 where 0), scaled (T / 10^4 K)^(1/6);
  * van der Waals by neutral H:
      - field > 0: ABO theory (Anstee, Barklem & O'Mara), packed as sigma.alpha as in VALD: integer part = cross-section
        sigma [a0^2] at 10 km/s, fractional part = velocity exponent alpha. E.g. 840.24 for Fe I 6301.5.
      - field < 0: Kurucz value, scaled (T / 10^4 K)^0.3;
      - field = 0: Unsold's approximation x 2.
    `abo={index: (sigma, alpha)}` in read_linelist overrides the file. abo_cross_section() gives sigma, alpha from the
    ABO tables for s-p, p-d and d-f transitions.

Zeeman patterns are computed per line from J, L, S of both levels (LS coupling; Lightweaver's formulas).
'''

import os
import re
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import jax.numpy as jnp
from scipy.interpolate import RegularGridInterpolator

from .constants import CM_TO_EV, RY_EV, KB, AMU
from . import atoms

L_MAP = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6, "K": 7}


class Lines(NamedTuple):
    '''Per-line arrays (a JAX pytree). Wavelengths in vacuum, nm.'''
    lam0: jnp.ndarray            # (nl,) vacuum wavelength, nm
    loggf: jnp.ndarray           # (nl,)
    e_low: jnp.ndarray           # (nl,) lower-level energy, eV
    mass: jnp.ndarray            # (nl,) amu
    abund: jnp.ndarray           # (nl,) n_el / n_H
    stage: jnp.ndarray           # (nl,) 0 = neutral, 1 = singly ionized, 2 = doubly ionized
    lnU: jnp.ndarray             # (nl, 3, n_T) partition functions of the element
    ip: jnp.ndarray              # (nl, 2) eV
    log_grad: jnp.ndarray        # (nl,) log10 gamma_rad [s^-1]
    log_gs: jnp.ndarray          # (nl,) log10 gamma_Stark / n_e at 10^4 K [s^-1 m^3]
    log_gw: jnp.ndarray          # (nl,) log10 gamma_vdW / n_H at 10^4 K [s^-1 m^3] (non-ABO lines)
    abo: jnp.ndarray             # (nl,) bool
    abo_sigma: jnp.ndarray       # (nl,) a0^2
    abo_alpha: jnp.ndarray       # (nl,)
    z_alpha: jnp.ndarray         # (nl, nc) Zeeman components: M_low - M_up (-1, 0, +1)
    z_strength: jnp.ndarray      # (nl, nc) normalized strengths (0 for padding)
    z_shift: jnp.ndarray         # (nl, nc) g_low M_low - g_up M_up, in units of the Zeeman splitting


def air_to_vac(w_air_nm):
    '''Air -> vacuum wavelength in nm (VALD: Birch & Downs 1994). Valid above 200 nm.'''
    w_air_nm = np.asarray(w_air_nm, np.float64)
    s = 1e3 / w_air_nm                                                      # 1 / micron
    n = 1.0 + 0.00008336624212083 + 0.02408926869968 / (130.1065924522 - s * s) + 0.0001599740894897 / (38.92568793293 - s * s)
    return w_air_nm * n


# ---------------------------------------------------------------- Zeeman (LS coupling; formulas from Lightweaver, MIT licence,
# C. Osborne, following del Toro Iniesta 2003, p. 137)

def _lande(J, L, S):
    if J == 0:
        return 0.0
    return float(1.5 + (S * (S + 1) - L * (L + 1)) / (2 * J * (J + 1)))


def _strength(Ju, Mu, Jl, Ml):
    alpha = int(Ml - Mu)
    dJ = int(Ju - Jl)
    if dJ == 0:
        s = {0: 2 * Mu ** 2, -1: (Ju + Mu) * (Ju - Mu + 1), 1: (Ju - Mu) * (Ju + Mu + 1)}[alpha]
    elif dJ == 1:
        s = {0: 2 * ((Jl + 1) ** 2 - Ml ** 2), -1: (Jl + Ml + 1) * (Jl + Ml + 2), 1: (Jl - Ml + 1) * (Jl - Ml + 2)}[alpha]
    elif dJ == -1:
        s = {0: 2 * ((Ju + 1) ** 2 - Mu ** 2), -1: (Ju - Mu + 1) * (Ju - Mu + 2), 1: (Ju + Mu + 1) * (Ju + Mu + 2)}[alpha]
    else:
        raise ValueError(f"dJ = {dJ}")
    return float(s)


def _m_range(J):
    return [-J + k for k in range(int(2 * J) + 1)]


def zeeman_pattern(J_low, label_low, J_up, label_up):
    '''Components (alpha, strength, shift) of one line; labels end in <2S+1><L>, e.g. "z5P".'''
    Jl = Fraction(J_low).limit_denominator(2)
    Ju = Fraction(J_up).limit_denominator(2)
    Ll, Lu = L_MAP[label_low[-1]], L_MAP[label_up[-1]]
    Sl, Su = Fraction(int(label_low[-2]) - 1, 2), Fraction(int(label_up[-2]) - 1, 2)
    gl, gu = _lande(Jl, Ll, Sl), _lande(Ju, Lu, Su)

    alpha, strength, shift = [], [], []
    norm = np.zeros(3)
    for ml in _m_range(Jl):
        for mu in _m_range(Ju):
            if abs(ml - mu) <= 1:
                alpha.append(int(ml - mu))
                shift.append(gl * ml - gu * mu)
                strength.append(_strength(Ju, mu, Jl, ml))
                norm[alpha[-1] + 1] += strength[-1]

    alpha = np.array(alpha, np.int32)
    strength = np.array(strength) / norm[alpha + 1]
    return alpha, strength, np.array(shift, np.float64)


# ---------------------------------------------------------------- ABO

_ABO = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "abo.npz"))


def n_star(ip_ev, e_ev, charge=0):
    '''Effective principal quantum number of a level at energy e_ev below the limit ip_ev.'''
    return np.sqrt((charge + 1) ** 2 * RY_EV / (ip_ev - e_ev))


def abo_cross_section(kind, n_low_l, n_high_l):
    '''
    ABO (sigma [a0^2], alpha) for a transition of type kind ("sp", "pd", "df"); n_low_l, n_high_l: n* of the electron
    in the level with the lower / higher orbital angular momentum (not lower / upper energy). None outside the tables.
    Example, Fe I 6301.5 (upper e5D has the 5s electron, lower z5P the 4p one):
        ip = 7.9024; abo_cross_section("sp", n_star(ip, 45333.872 * 1.2398e-4), n_star(ip, 29469.022 * 1.2398e-4))
        -> (840.2, 0.243)
    '''
    g0, g1 = _ABO[f"{kind}_n_low_l"], _ABO[f"{kind}_n_high_l"]
    if not (g0[0] <= n_low_l <= g0[-1] and g1[0] <= n_high_l <= g1[-1]):
        return None
    pt = [[n_low_l, n_high_l]]
    s = RegularGridInterpolator((g0, g1), _ABO[f"{kind}_sigma"])(pt)[0]
    a = RegularGridInterpolator((g0, g1), _ABO[f"{kind}_alpha"])(pt)[0]
    return float(s), float(a)


def _unsold_log_gw(z, ion, e_low, e_up):
    '''log10 gamma_6 / n_H [cgs] at 10^4 K from Unsold (Gray 2005).'''
    ip = atoms.IP[z - 1, ion] if ion < 2 else 1e3
    dl = ip - e_low
    du = max(ip - e_up, 0.3)
    c6 = max(0.3e-30 * (ion + 1) ** 2 * (1.0 / du ** 2 - 1.0 / dl ** 2), 1e-36)
    mu = AMU * 1e3 / (1.0 / 1.008 + 1.0 / atoms.MASS[z - 1])
    v = np.sqrt(8.0 * KB * 1e7 * 1.0e4 / (np.pi * mu))
    return float(np.log10(17.0 * v ** 0.6 * c6 ** 0.4))


# ---------------------------------------------------------------- reader

def read_linelist(path, abo=None, verbose=True):
    '''Kurucz-format file -> Lines. abo: optional {line index: (sigma, alpha)}, overriding the file.'''
    rows = [r for r in open(path).read().splitlines() if r.strip()]
    nl = len(rows)

    def f(r, a, b):
        s = r[a:b].strip()
        return float(s) if s else 0.0

    out = {k: np.zeros(nl) for k in ("lam0", "loggf", "e_low", "log_grad", "log_gs", "log_gw", "abo_sigma", "abo_alpha")}
    z_el = np.zeros(nl, np.int64)
    stage = np.zeros(nl, np.int64)
    is_abo = np.zeros(nl, bool)
    pats = []

    for i, r in enumerate(rows):
        lam_air = f(r, 0, 11)
        sp = r[18:24].strip().split(".")
        z_el[i] = int(sp[0])
        stage[i] = int(sp[1][:2]) if len(sp) > 1 else 0

        lev = [(abs(f(r, 24, 36)) * CM_TO_EV, f(r, 36, 41), r[42:52].strip()),
               (abs(f(r, 52, 64)) * CM_TO_EV, f(r, 64, 69), r[70:80].strip())]
        lev.sort(key=lambda x: x[0])                                        # lower, upper by energy
        (el, jl, labl), (eu, ju, labu) = lev

        out["lam0"][i] = lam_air if lam_air < 200.0 else air_to_vac(lam_air)
        out["loggf"][i] = f(r, 11, 18) + f(r, 109, 115) + f(r, 118, 124)
        out["e_low"][i] = el

        grad, gs, gw = f(r, 80, 86), f(r, 86, 92), f(r, 92, 98)
        out["log_grad"][i] = grad if grad != 0.0 else np.log10(0.2223 / (lam_air * 1e-7) ** 2)
        out["log_gs"][i] = (gs if gs != 0.0 else -5.0) - 6.0
        if gw > 0.0:
            is_abo[i] = True
            out["abo_sigma"][i] = np.floor(gw)
            out["abo_alpha"][i] = gw - np.floor(gw)
        else:
            gw = gw if gw < 0.0 else _unsold_log_gw(z_el[i], stage[i], el, eu) + np.log10(2.0)
            out["log_gw"][i] = gw - 6.0
        pats.append(zeeman_pattern(jl, labl, ju, labu))

    for i, (s, a) in (abo or {}).items():
        is_abo[i] = True
        out["abo_sigma"][i] = s
        out["abo_alpha"][i] = a

    nc = max(len(p[0]) for p in pats)
    za = np.zeros((nl, nc), np.int32)
    zs = np.zeros((nl, nc))
    zd = np.zeros((nl, nc))
    for i, (a, s, d) in enumerate(pats):
        za[i, :len(a)] = a
        zs[i, :len(a)] = s
        zd[i, :len(a)] = d

    if verbose:
        for i in range(nl):
            damp = f"ABO {out['abo_sigma'][i]:.0f}/{out['abo_alpha'][i]:.3f}" if is_abo[i] else f"vdW log {out['log_gw'][i] + 6:.2f}"
            print(f"  line {i}: Z {z_el[i]} stage {stage[i]}, {out['lam0'][i]:.4f} nm (vac), log gf {out['loggf'][i]:.3f}, "
                  f"E_low {out['e_low'][i]:.3f} eV, {damp}, {len(pats[i][0])} Zeeman components")

    zi = z_el - 1
    return Lines(lam0=jnp.asarray(out["lam0"]), loggf=jnp.asarray(out["loggf"]), e_low=jnp.asarray(out["e_low"]),
                 mass=jnp.asarray(atoms.MASS[zi]), abund=jnp.asarray(atoms.ABUND[zi]), stage=jnp.asarray(stage),
                 lnU=jnp.asarray(atoms.LNU[zi]), ip=jnp.asarray(atoms.IP[zi]),
                 log_grad=jnp.asarray(out["log_grad"]), log_gs=jnp.asarray(out["log_gs"]), log_gw=jnp.asarray(out["log_gw"]),
                 abo=jnp.asarray(is_abo), abo_sigma=jnp.asarray(out["abo_sigma"]), abo_alpha=jnp.asarray(out["abo_alpha"]),
                 z_alpha=jnp.asarray(za), z_strength=jnp.asarray(zs), z_shift=jnp.asarray(zd))
