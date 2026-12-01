'''Physical constants, SI (CODATA 2018). Intensities are in kW m^-2 nm^-1 sr^-1, wavelengths in nm.'''

import numpy as np

C = 2.99792458e8                 # m / s
H = 6.62607015e-34               # J s
KB = 1.380649e-23                # J / K
KB_EV = 8.617333262e-5           # eV / K
EV = 1.602176634e-19             # J
ME = 9.1093837015e-31            # kg
QE = 1.602176634e-19             # C
AMU = 1.66053906660e-27          # kg
A0 = 5.29177210903e-11           # Bohr radius, m
RY_EV = 13.605693122994          # Rydberg energy, eV
E_RYD = RY_EV * EV               # J

CM_TO_EV = 1.239841984e-4        # 1 cm^-1 in eV
HC_KB_NM = H * C / KB * 1e9      # hc / k, K nm
PI_E2_MC = 2.6540081e-6          # pi e^2 / (m_e c) in SI: e^2 / (4 eps0 m_e c), m^2 s^-1
SAHA = (2.0 * np.pi * ME * KB / H ** 2) ** 1.5           # m^-3 K^-1.5
TWOHC2_NM5 = 2.0 * H * 1e-3 * C ** 2 * 1e36              # 2 h c^2 in kJ s m^2 s^-2, with nm^5 -> m^5: Planck in kW m^-2 nm^-1 sr^-1
DLAMBDA_B = QE / (4.0 * np.pi * ME * C * 1e9)            # Zeeman splitting: dlambda_B [nm] = DLAMBDA_B * lambda0^2 [nm^2] * B [T]
SQRT_PI = np.sqrt(np.pi)
