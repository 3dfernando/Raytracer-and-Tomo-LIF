"""Python companion of CUDA_Raytracer_R18: camera model, config writer, PFM reader and analytic phantoms.

Everything here is an independent numpy re-implementation used to validate the CUDA renderer.

Grid convention (same as the renderer header): box centre O, size L, N cells, spacing d = L/N,
cell centre x_i = O - L/2 + (i + 0.5) d. Arrays are indexed [k, j, i] = [z, y, x].
"""
import os
import numpy as np
from scipy.special import erf

# --------------------------------------------------------------------------------------------- I/O
def read_pfm(path):
    """Reads a PFM written by CImg. Returns array [row, column] with row 0 = first image row (y = 0)."""
    with open(path, 'rb') as f:
        kind = f.readline().strip()
        assert kind in (b'Pf', b'PF'), kind
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        dt = '<f4' if scale < 0 else '>f4'
        a = np.frombuffer(f.read(), dt, w * h * (3 if kind == b'PF' else 1))
    a = a.reshape(h, w, -1)[..., 0] if kind == b'PF' else a.reshape(h, w)
    return np.flipud(a).astype(np.float64)  # PFM stores the bottom row first


def cell_centres(n, size, centre):
    d = size / n
    return centre - size / 2 + (np.arange(n) + 0.5) * d


# --------------------------------------------------------------------------------------------- cameras
class Camera:
    def __init__(self, sensor_pos, target=(0, 0, 0), W=1024, H=1024, sensor_w=0.015, sensor_h=0.015,
                 fnumber=1e6, lens_z=0.115, focal=0.105):
        self.sensor_pos = np.asarray(sensor_pos, float); self.target = np.asarray(target, float)
        self.W, self.H, self.sw, self.sh = W, H, sensor_w, sensor_h
        self.fnumber, self.lens_z, self.focal = fnumber, lens_z, focal

    def rotation(self):
        """Columns: camera x, camera y, unit vector target->sensor (same definition as the renderer)."""
        b = self.sensor_pos - self.target; b /= np.linalg.norm(b)
        den = b[0] ** 2 + b[1] ** 2
        if den < 1e-12:
            s = 1.0 if b[2] > 0 else -1.0
            return np.diag([1.0, s, s])
        R = np.empty((3, 3))
        R[0, 0] = 1 + b[0] ** 2 * (b[2] - 1) / den; R[0, 1] = b[0] * b[1] * (b[2] - 1) / den; R[0, 2] = b[0]
        R[1, 0] = R[0, 1]; R[1, 1] = 1 + b[1] ** 2 * (b[2] - 1) / den; R[1, 2] = b[1]
        R[2, 0] = -b[0]; R[2, 1] = -b[1]; R[2, 2] = b[2]
        return R

    def chief_rays(self, step=1):
        """Pinhole (chief) rays through the lens centre for pixel centres. Returns origin (3,), dirs [H', W', 3]."""
        R = self.rotation()
        px = np.arange(0, self.W, step); py = np.arange(0, self.H, step)
        X1 = ((px + 0.5) / self.W - 0.5) * self.sw
        Y1 = ((py + 0.5) / self.H - 0.5) * self.sh
        X1, Y1 = np.meshgrid(X1, Y1)
        phi = -X1 / self.lens_z; theta = -Y1 / self.lens_z
        local = np.stack([phi, theta, np.ones_like(phi)], -1)
        d = -(local @ R.T)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = self.sensor_pos - R[:, 2] * self.lens_z
        return o, d

    def conf_lines(self, idx):
        f = lambda v: ' '.join(f'{x:.10g}' for x in np.atleast_1d(v))
        return [f'CP_ImageWidthPixels {idx} {self.W}', f'CP_ImageHeightPixels {idx} {self.H}',
                f'CP_sensorWidth {idx} {self.sw}', f'CP_sensorHeight {idx} {self.sh}',
                f'CP_lensFnumber {idx} {self.fnumber:.10g}', f'CP_lensZlocation {idx} {self.lens_z}',
                f'CP_lensFocalLength {idx} {self.focal}', f'CP_cameraTarget {idx} {f(self.target)}',
                f'CP_cameraSensorPosition {idx} {f(self.sensor_pos)}']


def standard_cameras(**kw):
    """Four cameras on a 1.3225 m sphere (focus distance of the 105 mm lens), different azimuths/elevations."""
    r = 1.3225
    out = []
    for az, el in [(30, 22), (125, 22), (215, -30), (300, -30)]:
        a, e = np.radians(az), np.radians(el)
        out.append(Camera([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], **kw))
    return out


def write_conf(path, cameras, vtk_file, rays=1, extra=(), box_size=None, box_origin=None, ior=None, crlf=False):
    lines = [f'Glowbox_CameraCount {len(cameras)}', 'RP_NumberOfThreadsPerSide 8', f'RP_RaysTracedPerPixel {rays}']
    if box_size is not None: lines.append('RP_BoxSize ' + ' '.join(f'{v:.10g}' for v in np.atleast_1d(box_size)))
    if box_origin is not None: lines.append('RP_BoxOrigin ' + ' '.join(f'{v:.10g}' for v in np.atleast_1d(box_origin)))
    lines.append(f'RP_BoxDataFile {vtk_file}')
    lines.append('RP_IORScale ' + (' '.join(str(v) for v in ior) if ior is not None else '0'))
    lines += list(extra)
    for i, c in enumerate(cameras):
        lines += [''] + c.conf_lines(i)
    with open(path, 'w', newline='') as f:
        f.write(('\r\n' if crlf else '\n').join(lines) + '\n')


# --------------------------------------------------------------------------------------------- geometry
def box_chords(o, d, bmin, bmax):
    """Slab test for many rays. Returns t0, t1 (t1 <= t0 means miss)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / d
        ta = (bmin - o) * inv; tb = (bmax - o) * inv
    tmin = np.nanmax(np.minimum(ta, tb), -1); tmax = np.nanmin(np.maximum(ta, tb), -1)
    return np.maximum(tmin, 0.0), tmax


# --------------------------------------------------------------------------------------------- phantoms
def uniform_projection(o, d, bmin, bmax, value=1.0):
    t0, t1 = box_chords(o, d, bmin, bmax)
    return value * np.clip(t1 - t0, 0, None)


def gaussian_field(x, y, z, blobs):
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
    E = np.zeros(Z.shape, np.float64)
    for (cx, cy, cz, s, a) in blobs:
        E += a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) / (2 * s ** 2))
    return E


def gaussian_projection(o, d, bmin, bmax, blobs):
    """Exact line integral of a sum of isotropic Gaussians along the part of each ray inside the box."""
    t0, t1 = box_chords(o, d, bmin, bmax)
    out = np.zeros(d.shape[:-1])
    hit = t1 > t0
    for (cx, cy, cz, s, a) in blobs:
        oc = o - np.array([cx, cy, cz])
        tc = -(d @ oc) if oc.ndim == 1 else -(d * oc).sum(-1)
        dperp2 = (oc ** 2).sum(-1) - tc ** 2
        val = a * s * np.sqrt(np.pi / 2) * np.exp(-dperp2 / (2 * s ** 2)) * (
            erf((t1 - tc) / (np.sqrt(2) * s)) - erf((t0 - tc) / (np.sqrt(2) * s)))
        out += np.where(hit, val, 0)
    return out


def helix_field_xyz(X, Y, Z):
    """Analytic form of '00 - Ground Truth.vtk' (identified to float precision, rms residual 7e-8):
    E = 2 sin^2(250 r) exp(-(r/0.02)^5) [1 + cos(5 theta + 250 z)]  (r, theta: cylindrical about the z axis, SI units)."""
    r = np.hypot(X, Y); th = np.arctan2(Y, X)
    return 2 * np.sin(250 * r) ** 2 * np.exp(-(r / 0.02) ** 5) * (1 + np.cos(5 * th + 250 * Z))


def helix_field(x, y, z):
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
    return helix_field_xyz(X, Y, Z)


def numeric_projection(fn, o, d, bmin, bmax, n=4000, chunk=20000):
    """Reference line integral of an analytic field by Gauss-Legendre quadrature on the chord (n nodes)."""
    t0, t1 = box_chords(o, d, bmin, bmax)
    shp = d.shape[:-1]; dd = d.reshape(-1, 3); a = t0.ravel(); b = t1.ravel()
    out = np.zeros(len(dd))
    xg, wg = np.polynomial.legendre.leggauss(n)
    for s in range(0, len(dd), chunk):
        sl = slice(s, s + chunk); ok = b[sl] > a[sl]
        if not ok.any(): continue
        aa, bb, ds = a[sl][ok], b[sl][ok], dd[sl][ok]
        t = 0.5 * (bb - aa)[:, None] * xg[None, :] + 0.5 * (bb + aa)[:, None]
        P = o[None, None, :] + t[..., None] * ds[:, None, :]
        v = fn(P[..., 0], P[..., 1], P[..., 2])
        res = np.zeros(ok.shape); res[ok] = 0.5 * (bb - aa) * (v * wg[None, :]).sum(-1)
        out[sl] = res
    return out.reshape(shp)
