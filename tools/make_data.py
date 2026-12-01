'''
Builds the data files that ship with adora_synth. Run once; the package itself never needs lightweaver.

    python tools/make_data.py /path/to/snapi/atom.cc

Needs lightweaver (pip install lightweaver==0.16.1). Writes:
  adora_synth/data/atoms.npz  : Z = 1..92: mass [amu], abundance (n/n_H), ionization potentials of stages I and II [eV],
                                ln U(T) of stages I-III on the Kurucz temperature grid (lightweaver's KuruczPfTable,
                                i.e. the RH tables). Missing stages copy the last available one, with IP = 1000 eV.
  adora_synth/data/abo.npz    : ABO cross-section tables (sigma [a0^2] at 10 km/s, velocity exponent alpha) for s-p, p-d,
                                d-f transitions on their n* grids, parsed from SNAPI's atom.cc.
  examples/falc.txt           : FAL-C (Fontenla et al. 1993) height, T, n_e, n_Htot, v_turb, from lightweaver.fal.Falc82.
'''

import os
import re
import sys

import numpy as np
import lightweaver as lw
from lightweaver.atomic_table import KuruczPfTable
from lightweaver.fal import Falc82

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = 1.602176634e-19
NZ = 92
NSTAGE = 3

# ---------------------------------------------------------------- atoms

pf = KuruczPfTable()
tpf = np.asarray(pf.Tpf, np.float64)

mass = np.zeros(NZ)
abund = np.zeros(NZ)
ip = np.full((NZ, NSTAGE - 1), 1e3)
lnU = np.zeros((NZ, NSTAGE, tpf.size))

for k in range(NZ):
    z = k + 1
    el = lw.PeriodicTable[z]
    p = pf[el]
    ns = min(NSTAGE, p.pf.shape[0])

    mass[k] = el.mass
    abund[k] = 1.0 if z == 1 else p.abundance
    lnU[k, :ns] = p.pf[:ns]
    lnU[k, ns:] = p.pf[ns - 1]

    for s in range(min(NSTAGE - 1, ns - 1)):
        ip[k, s] = float(p.ionPot[s]) / EV

np.savez(os.path.join(ROOT, "adora_synth", "data", "atoms.npz"), mass=mass, abund=abund, ip=ip, lnU=lnU, tpf=tpf)
print("atoms.npz: Fe IP", ip[25], "eV, abundance", abund[25])

# ---------------------------------------------------------------- ABO tables

src = open(sys.argv[1]).read()


def table(name):
    body = re.search(name + r"\s*\[\d+\]\[\d+\]\s*=\s*\{(.*?)\};", src, re.S).group(1)
    rows = re.findall(r"\{([^{}]*)\}", body)
    return np.array([[float(x) for x in r.replace(" ", "").split(",") if x] for r in rows])


grids = {"sp": (1.0 + 0.1 * np.arange(21), 1.3 + 0.1 * np.arange(18)),
         "pd": (1.3 + 0.1 * np.arange(18), 2.3 + 0.1 * np.arange(18)),
         "df": (2.3 + 0.1 * np.arange(18), 3.3 + 0.1 * np.arange(18))}

out = {}
for k, (g0, g1) in grids.items():
    out[f"{k}_n_low_l"] = g0
    out[f"{k}_n_high_l"] = g1
    out[f"{k}_sigma"] = table(f"sigma_{k}_table")
    out[f"{k}_alpha"] = table(f"alpha_{k}_table")
    assert out[f"{k}_sigma"].shape == (g0.size, g1.size) == out[f"{k}_alpha"].shape

np.savez(os.path.join(ROOT, "adora_synth", "data", "abo.npz"), **out)
print("abo.npz:", {k: v.shape for k, v in out.items() if k.endswith("sigma")})

# ---------------------------------------------------------------- FAL-C

fal = Falc82()
z = np.asarray(fal.z)[::-1]                    # bottom first, height increasing
cols = np.stack([z - z[0], np.asarray(fal.temperature)[::-1], np.asarray(fal.ne)[::-1],
                 np.asarray(fal.nHTot)[::-1], np.asarray(fal.vturb)[::-1]], axis=1)
np.savetxt(os.path.join(ROOT, "examples", "falc.txt"), cols, fmt="%.6e",
           header="FAL-C (Fontenla et al. 1993, via lightweaver.fal.Falc82), bottom first, SI\n"
                  "height_m  T_K  ne_m-3  nHtot_m-3  vturb_m/s")
print("falc.txt:", cols.shape[0], "points")
