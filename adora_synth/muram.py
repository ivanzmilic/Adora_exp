'''
Minimal MURaM snapshot reader: memory-mapped, returns columns in SI ready for the synthesis, for any viewing angle.

Coordinates. MURaM uses x for the vertical. This reader transposes the cube to the usual notation, x and y horizontal
and z vertical (up), the same way as muram_to_cube.py:
    x = MURaM y,   y = MURaM z,   z = MURaM x (vertical)
and the same for the vector components (v_z = MURaM v_x, B_x = MURaM B_y, ...). This is a cyclic relabelling, so the
frame stays right-handed. All arrays come back as (x, y, z) with the bottom of the box first.

Files. MURaM writes float32 cubes, CGS, one file per variable, binary order (MURaM z, y, x) = (y, x, z) here, with the
vertical changing fastest:
standard runs  Header.<it>, eosT, eosP, result_prim_1..3 (MURaM v_x, v_y, v_z), result_prim_5..7 (MURaM B_x, B_y, B_z);
subdomain runs Header_Sub.<it>, subdomain_8 (T), _9 (P), _1.._3 (v), _5.._7 (B).
B is in code units: B [G] = B_code * sqrt(4 pi).

Only T and P_g are read for the thermodynamics: n_e and n_Htot come later from the EOS (MLP + Saha, eos.ne_nh).

Viewing angle: mu = cos(theta), theta measured from the vertical (z), and the azimuth phi of the direction towards the
observer, measured in the horizontal plane from x towards y. For mu < 1 the cube is tilted: every layer is shifted
horizontally (linear interpolation, periodic) so that each inclined ray becomes a column, and v and B are projected on
the line of sight. The horizontal domain is assumed periodic (true for MURaM boxes, and for the subdomain files, which
keep the full horizontal extent).
'''

import os

import numpy as np
from scipy.ndimage import shift as shift_image

# File names of every variable, with the components already in our notation (x, y horizontal, z vertical)
FILES = {"standard": ("Header", {"T": "eosT", "P": "eosP",
                                 "vx": "result_prim_2", "vy": "result_prim_3", "vz": "result_prim_1",
                                 "bx": "result_prim_6", "by": "result_prim_7", "bz": "result_prim_5"}),
         "subdomain": ("Header_Sub", {"T": "subdomain_8", "P": "subdomain_9",
                                      "vx": "subdomain_2", "vy": "subdomain_3", "vz": "subdomain_1",
                                      "bx": "subdomain_6", "by": "subdomain_7", "bz": "subdomain_5"})}


def header(path, it):
    '''(kind, shape (nx, ny, nz), cell size [m] (dx, dy, dz), time [s]), in our notation (z vertical).'''
    for kind, (name, _) in FILES.items():
        f = os.path.join(path, f"{name}.{it:06d}")
        if os.path.exists(f):
            h = np.loadtxt(f)                                       # MURaM order: (x vertical, y, z)
            n = [int(h[1]), int(h[2]), int(h[0])]
            d = [h[4], h[5], h[3]]
            return kind, tuple(n), np.array(d) * 1e-2, float(h[6])
    raise FileNotFoundError(f"no Header.{it:06d} or Header_Sub.{it:06d} in {path}")


def read_columns(path, it, xs=slice(None), ys=slice(None), zs=slice(None), mu=1.0, phi=0.0):
    '''
    Columns x in `xs`, y in `ys` (slices, the step is allowed), vertical layers z in `zs` (index 0 = bottom),
    seen at mu = cos(theta) and azimuth phi [rad] (see the module docstring for the coordinates).

    Returns a dict, each array (n_x, n_y, n_z) float64 with the bottom first:
        T [K], Pg [Pa], vz [m/s, line-of-sight velocity, > 0 = towards the observer], b [T], gb [rad, inclination to
        the line of sight], cb [rad, azimuth around it],
    and z [m] (n_z,): the distance along the ray from the first selected layer (= height / mu), and time [s].
    The column (i, j) is the ray that leaves the bottom layer at the centre of cell (xs[i], ys[j]).
    '''
    kind, (nx, ny, nz), d, time = header(path, it)
    names = FILES[kind][1]

    iz = np.arange(nz)[zs]
    height = (iz - iz[0]) * d[2]

    # Horizontal offset of the ray from its starting point, in cells, at every layer
    sin_t = np.sqrt(1.0 - mu * mu)
    off_x = height * sin_t / mu * np.cos(phi) / d[0]
    off_y = height * sin_t / mu * np.sin(phi) / d[1]

    # Which cells to read. For mu = 1 just the selected ones. For mu < 1 the whole patch at full resolution, with a
    # margin wide enough for the rays (periodic indices); the step is applied after the tilt.
    x0, x1, xstep = xs.indices(nx)
    y0, y1, ystep = ys.indices(ny)
    if mu == 1.0:
        mx, my = 0, 0
        ix, iy = np.arange(x0, x1, xstep), np.arange(y0, y1, ystep)
    else:
        mx = int(np.ceil(np.abs(off_x).max())) + 1
        my = int(np.ceil(np.abs(off_y).max())) + 1
        ix = np.arange(x0 - mx, x1 + mx) % nx
        iy = np.arange(y0 - my, y1 + my) % ny

    def get(var):
        # The file is (y, x, z) in our notation. Reading row by row is much faster than a fancy-index gather.
        a = np.memmap(os.path.join(path, f"{names[var]}.{it:06d}"), np.float32, "r", shape=(ny, nx, nz))
        a = np.stack([a[j][ix][:, iz] for j in iy], axis=1).astype(np.float64)          # (x, y, z)
        if mu == 1.0:
            return a
        for k in range(a.shape[-1]):                                                    # tilt: shift every layer
            a[:, :, k] = shift_image(a[:, :, k], (-off_x[k], -off_y[k]), order=1, mode="grid-wrap")
        return a[mx:a.shape[0] - mx:xstep, my:a.shape[1] - my:ystep]

    T = get("T")
    Pg = get("P") * 0.1                                                          # dyn/cm^2 -> Pa
    v = [get(c) * 1e-2 for c in ("vx", "vy", "vz")]                              # cm/s -> m/s
    B = [get(c) * np.sqrt(4.0 * np.pi) * 1e-4 for c in ("bx", "by", "bz")]      # code -> G -> T

    # Line of sight n (towards the observer) and two directions across it, e1 and e2, as (x, y, z) components.
    # For mu = 1 and phi = 0: n = z, e1 = x and e2 = y, so the azimuth is measured from x.
    n = (sin_t * np.cos(phi), sin_t * np.sin(phi), mu)
    e1 = (mu * np.cos(phi), mu * np.sin(phi), -sin_t)
    e2 = (-np.sin(phi), np.cos(phi), 0.0)
    dot = lambda a, e: a[0] * e[0] + a[1] * e[1] + a[2] * e[2]

    b_los, b1, b2 = dot(B, n), dot(B, e1), dot(B, e2)
    b_perp = np.sqrt(b1 ** 2 + b2 ** 2)

    return {"z": height / mu, "T": T, "Pg": Pg, "vz": dot(v, n), "b": np.sqrt(b_los ** 2 + b_perp ** 2),
            "gb": np.arctan2(b_perp, b_los), "cb": np.arctan2(b2, b1), "time": time}
