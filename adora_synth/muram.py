'''
Minimal MURaM snapshot reader: memory-mapped, returns columns in SI ready for the synthesis, for any viewing angle.

MURaM writes float32 cubes, CGS, binary order (z, y, x) with x (vertical, up) fastest, one file per variable:
standard runs  Header.<it>, eosT, eosP, result_prim_1..3 (v_x, v_y, v_z), result_prim_5..7 (B_x, B_y, B_z);
subdomain runs Header_Sub.<it>, subdomain_8 (T), _9 (P), _1.._3 (v), _5.._7 (B).
B is in code units: B [G] = B_code * sqrt(4 pi).

Only T and P_g are read for the thermodynamics: n_e and n_Htot come later from the EOS (MLP + Saha, eos.ne_nh).

Viewing angle: mu = cos(theta), theta measured from the vertical, and the azimuth phi of the direction towards the
observer, measured in the horizontal plane from MURaM y towards MURaM z. For mu < 1 the cube is tilted: every layer is
shifted horizontally (linear interpolation, periodic) so that each inclined ray becomes a column, and v and B are
projected on the line of sight. The horizontal domain is assumed periodic (true for MURaM boxes, and for the
subdomain files, which keep the full horizontal extent).
'''

import os

import numpy as np
from scipy.ndimage import shift as shift_image

FILES = {"standard": ("Header", {"T": "eosT", "P": "eosP", "vx": "result_prim_1", "vy": "result_prim_2", "vz": "result_prim_3",
                                 "bx": "result_prim_5", "by": "result_prim_6", "bz": "result_prim_7"}),
         "subdomain": ("Header_Sub", {"T": "subdomain_8", "P": "subdomain_9", "vx": "subdomain_1", "vy": "subdomain_2",
                                      "vz": "subdomain_3", "bx": "subdomain_5", "by": "subdomain_6", "bz": "subdomain_7"})}


def header(path, it):
    '''(kind, shape (nx_vert, ny, nz), cell size [m] (3,), time [s]).'''
    for kind, (name, _) in FILES.items():
        f = os.path.join(path, f"{name}.{it:06d}")
        if os.path.exists(f):
            h = np.loadtxt(f)
            return kind, tuple(int(x) for x in h[:3]), h[3:6] * 1e-2, float(h[6])
    raise FileNotFoundError(f"no Header.{it:06d} or Header_Sub.{it:06d} in {path}")


def read_columns(path, it, ys=slice(None), zs=slice(None), layers=slice(None), mu=1.0, phi=0.0):
    '''
    Columns of MURaM y in `ys`, z in `zs` (slices, the step is allowed), vertical layers in `layers` (index 0 = bottom),
    seen at mu = cos(theta) and azimuth phi [rad] (see the module docstring).

    Returns a dict, each array (n_y, n_z, nz) float64 with the bottom first:
        T [K], Pg [Pa], vz [m/s, line-of-sight velocity, > 0 = towards the observer], b [T], gb [rad, inclination to
        the line of sight], cb [rad, azimuth around it],
    and z [m] (nz,): the distance along the ray from the first selected layer (= height / mu), and time [s].
    The column (i, j) is the ray that leaves the bottom layer at the centre of MURaM cell (ys[i], zs[j]).
    '''
    kind, shape, dx, time = header(path, it)
    nv, ny, nz = shape
    names = FILES[kind][1]

    iv = np.arange(nv)[layers]
    height = (iv - iv[0]) * dx[0]

    # Horizontal offset of the ray from its starting point, in cells, at every layer
    sin_t = np.sqrt(1.0 - mu * mu)
    off_y = height * sin_t / mu * np.cos(phi) / dx[1]
    off_z = height * sin_t / mu * np.sin(phi) / dx[2]

    # Which cells to read. For mu = 1 just the selected ones. For mu < 1 the whole patch at full resolution, with a
    # margin wide enough for the rays (periodic indices); the step is applied after the tilt.
    y0, y1, ystep = ys.indices(ny)
    z0, z1, zstep = zs.indices(nz)
    if mu == 1.0:
        my, mz = 0, 0
        iy, iz = np.arange(y0, y1, ystep), np.arange(z0, z1, zstep)
    else:
        my = int(np.ceil(np.abs(off_y).max())) + 1
        mz = int(np.ceil(np.abs(off_z).max())) + 1
        iy = np.arange(y0 - my, y1 + my) % ny
        iz = np.arange(z0 - mz, z1 + mz) % nz

    def get(var):
        a = np.memmap(os.path.join(path, f"{names[var]}.{it:06d}"), np.float32, "r", shape=(nz, ny, nv))
        a = np.stack([a[i][iy][:, iv] for i in iz], axis=1).astype(np.float64)          # (y, z, vertical)
        if mu == 1.0:
            return a
        for k in range(a.shape[-1]):                                                    # tilt: shift every layer
            a[:, :, k] = shift_image(a[:, :, k], (-off_y[k], -off_z[k]), order=1, mode="grid-wrap")
        return a[my:a.shape[0] - my:ystep, mz:a.shape[1] - mz:zstep]

    T = get("T")
    Pg = get("P") * 0.1                                                          # dyn/cm^2 -> Pa
    v = [get(c) * 1e-2 for c in ("vx", "vy", "vz")]                              # cm/s -> m/s
    B = [get(c) * np.sqrt(4.0 * np.pi) * 1e-4 for c in ("bx", "by", "bz")]      # code -> G -> T

    # Line of sight n (towards the observer) and two directions across it, e1 and e2, as (x = up, y, z) components.
    # For mu = 1 and phi = 0: e1 = y and e2 = z, so the azimuth is measured from MURaM y.
    n = (mu, sin_t * np.cos(phi), sin_t * np.sin(phi))
    e1 = (-sin_t, mu * np.cos(phi), mu * np.sin(phi))
    e2 = (0.0, -np.sin(phi), np.cos(phi))
    dot = lambda a, e: a[0] * e[0] + a[1] * e[1] + a[2] * e[2]

    b_los, b1, b2 = dot(B, n), dot(B, e1), dot(B, e2)
    b_perp = np.sqrt(b1 ** 2 + b2 ** 2)

    return {"z": height / mu, "T": T, "Pg": Pg, "vz": dot(v, n), "b": np.sqrt(b_los ** 2 + b_perp ** 2),
            "gb": np.arctan2(b_perp, b_los), "cb": np.arctan2(b2, b1), "time": time}
