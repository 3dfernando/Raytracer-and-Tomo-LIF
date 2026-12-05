"""Writes synthetic DaVis-style camera model files (the format read by RP_CameraModel MODELFILE) that reproduce the
chief-ray geometry of CUDA_Raytracer_R18 cameras exactly (pinhole) or to a fitted 3rd-order polynomial (polynomial).

Used by validation test D: reconstructing R18 renders through these files must give the same result as the
RAYTRACE camera model.

Pixel convention: the DaVis models map world (mm) to pixel coordinates in which the centre of pixel index i is at
u = i (RP_PixelCenterOffset 0). The R18 pixel i is centred at sensor x1 = ((i + 0.5)/W - 0.5) * sensorWidth, so
u = x1 * W / sensorWidth + W/2 - 0.5.

Pinhole: Xc = M (Xw - C) with M = diag(-1, 1, -1) R^T (R = camera rotation of R18, C = lens centre); the R18 image
is mirrored relative to an OpenCV camera (diag(1, 1, -1) R^T has det -1), so the x axis is flipped in M and fx < 0.
M is decomposed as Rz(rz) Ry(ry) Rx(rx), the convention of PinholeWorldToCamera. No distortion.

Polynomial: at each of the z planes, u(X, Y) and v(X, Y) of the pinhole are fitted by the DaVis cubic
(10 terms in s, t) on a 41 x 41 grid covering the box; the fit residual is printed.
"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), '02 - Claude Code Glowbox Raytracing', 'tools'))
from glowbox import Camera, standard_cameras  # noqa


def axial_cameras(W=512, polar=30.0):
    """Typical tomo-PIV arrangement: 4 cameras on one side of the volume, viewing along -z at `polar` degrees from the
    z axis (calibration planes z = const are then nearly parallel to the sensors, as in a DaVis calibration)."""
    r = 1.3225; p = np.radians(polar); out = []
    for az in [45, 135, 225, 315]:
        a = np.radians(az)
        out.append(Camera([r * np.sin(p) * np.cos(a), r * np.sin(p) * np.sin(a), r * np.cos(p)], W=W, H=W))
    return out


def pinhole_params(cam):
    R = cam.rotation()
    C = (cam.sensor_pos - R[:, 2] * cam.lens_z) * 1000.0  # lens centre, mm
    M = np.diag([-1.0, 1.0, -1.0]) @ R.T
    ry = -np.arcsin(np.clip(M[2, 0], -1, 1)); rx = np.arctan2(M[2, 1], M[2, 2]); rz = np.arctan2(M[1, 0], M[0, 0])
    t = -M @ C
    spx = cam.sw / cam.W * 1000.0  # pixel pitch, mm (square pixels assumed by the DaVis model)
    assert abs(cam.sh / cam.H - cam.sw / cam.W) < 1e-15, 'the DaVis pinhole model has one pixel pitch'
    fx = -cam.lens_z * 1000.0; fy = cam.lens_z * 1000.0
    return dict(rx=rx, ry=ry, rz=rz, tx=t[0], ty=t[1], tz=t[2], fx=fx, fy=fy, spx=spx,
                x0=cam.W / 2 - 0.5, y0=cam.H / 2 - 0.5, k1=0.0, k2=0.0, p1=0.0, p2=0.0)


def pinhole_project(p, X, Y, Z):
    """Same formula as PinholeWorldToCamera (no distortion). mm -> pixels."""
    cx, sx, cy, sy, cz, sz = np.cos(p['rx']), np.sin(p['rx']), np.cos(p['ry']), np.sin(p['ry']), np.cos(p['rz']), np.sin(p['rz'])
    xc = p['tx'] + Z * (sx * sz + cx * cz * sy) - Y * (cx * sz - cz * sx * sy) + X * (cy * cz)
    yc = p['ty'] + Y * (cx * cz + sx * sz * sy) - Z * (cz * sx - cx * sy * sz) + X * (cy * sz)
    zc = p['tz'] + Z * (cx * cy) - X * sy + Y * (cy * sx)
    return p['fx'] * xc / zc / p['spx'] + p['x0'], p['fy'] * yc / zc / p['spx'] + p['y0']


def r18_project(cam, X, Y, Z):
    """Direct R18 chief-ray projection (independent check of pinhole_params). mm -> pixels."""
    R = cam.rotation(); C = cam.sensor_pos - R[:, 2] * cam.lens_z
    P = np.stack([X, Y, Z], -1) / 1000.0 - C
    q = P @ R  # = R^T (P - C)
    x1 = cam.lens_z * q[..., 0] / (-q[..., 2]); y1 = cam.lens_z * q[..., 1] / (-q[..., 2])
    return x1 * cam.W / cam.sw + cam.W / 2 - 0.5, y1 * cam.H / cam.sh + cam.H / 2 - 0.5


def terms(s, t):
    return np.stack([np.ones_like(s), s, s ** 2, s ** 3, t, t ** 2, t ** 3, s * t, s * t ** 2, s ** 2 * t], -1)


def polynomial_plane(cam, z, half):
    """Fits the DaVis cubic at plane z (mm) over |X|, |Y| <= half (mm). Returns the 29 values and the max residual [px]."""
    g = np.linspace(-half, half, 41)
    X, Y = np.meshgrid(g, g); Z = np.full_like(X, z)
    u, v = r18_project(cam, X, Y, Z)
    # xPrime = (X - ox)/fx ; s = 2 (xPrime - s0)/nx ; u = xPrime - dx(s, t)
    mmpp = (2 * half) / cam.W  # any scale works; this keeps xPrime in pixel-like units
    ox, fx, oy, fy = -half, mmpp, -half, mmpp
    xP = (X - ox) / fx; yP = (Y - oy) / fy
    s0, t0, nx, ny = cam.W / 2, cam.H / 2, cam.W, cam.H
    s = 2 * (xP - s0) / nx; t = 2 * (yP - t0) / ny
    A = terms(s.ravel(), t.ravel())
    a, *_ = np.linalg.lstsq(A, (xP - u).ravel(), rcond=None)
    b, *_ = np.linalg.lstsq(A, (yP - v).ravel(), rcond=None)
    res = max(np.abs(A @ a - (xP - u).ravel()).max(), np.abs(A @ b - (yP - v).ravel()).max())
    return [z, ox, fx, oy, fy, s0, t0, nx, ny] + list(a) + list(b), res


def write_pinhole(path, cams):
    keys = ['rx', 'ry', 'rz', 'tx', 'ty', 'tz', 'fx', 'fy', 'spx', 'x0', 'y0', 'k1', 'k2', 'p1', 'p2']
    with open(path, 'w') as f:
        f.write('##Synthetic pinhole calibration of CUDA_Raytracer_R18 cameras##\nCameraModel Pinhole\nCamera ' + ' '.join(keys) + '\n')
        for i, c in enumerate(cams):
            p = pinhole_params(c)
            f.write(f'{i + 1} ' + ' '.join(f'{p[k]:.17g}' for k in keys) + '\n')


def write_polynomial(path, cams, zplanes, half, descending=True):
    """Planes are written in descending z (as in the DaVis export of the original data) to exercise the sorting."""
    worst = 0.0
    with open(path, 'w') as f:
        f.write('##Synthetic polynomial calibration of CUDA_Raytracer_R18 cameras##\nCameraModel Polynomial\n'
                'Camera Plane zPosition[mm] ox fx oy fy s0 t0 nx ny a0 as as2 as3 at at2 at3 ast ast2 as2t b0 bs bs2 bs3 bt bt2 bt3 bst bst2 bs2t\n')
        for i, c in enumerate(cams):
            zs = sorted(zplanes, reverse=descending)
            for k, z in enumerate(zs):
                vals, res = polynomial_plane(c, z, half)
                worst = max(worst, res)
                f.write(f'{i + 1} {k + 1} ' + ' '.join(f'{v:.17g}' for v in vals) + '\n')
    return worst


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('outdir')
    ap.add_argument('--W', type=int, default=512)
    ap.add_argument('--zmin', type=float, default=-50); ap.add_argument('--zmax', type=float, default=50)
    ap.add_argument('--planes', type=int, default=11)
    ap.add_argument('--half', type=float, default=60, help='half width of the fitted region (mm)')
    ap.add_argument('--cameras', choices=['standard', 'axial'], default='standard')
    a = ap.parse_args()
    cams = standard_cameras(W=a.W, H=a.W) if a.cameras == 'standard' else axial_cameras(a.W)
    os.makedirs(a.outdir, exist_ok=True)
    # self-check: the pinhole parameters reproduce the R18 projection
    rng = np.random.default_rng(0); P = rng.uniform(-50, 50, (1000, 3))
    err = 0.0
    for c in cams:
        p = pinhole_params(c)
        u1, v1 = pinhole_project(p, *P.T); u2, v2 = r18_project(c, *P.T)
        err = max(err, np.abs(u1 - u2).max(), np.abs(v1 - v2).max())
    print(f'pinhole parameters vs R18 projection: max difference {err:.2e} px')
    write_pinhole(os.path.join(a.outdir, 'PinholeCalibration_R18.conf'), cams)
    res = write_polynomial(os.path.join(a.outdir, 'PolynomialCalibration_R18.conf'), cams,
                           np.linspace(a.zmin, a.zmax, a.planes), a.half)
    print(f'polynomial fit: max residual {res:.2e} px')
