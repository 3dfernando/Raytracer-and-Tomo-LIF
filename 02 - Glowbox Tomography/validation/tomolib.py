"""Helpers for the CUDA_Tomography_R04 validation: paths, renderer/solver runners, config writers, metrics.

The camera model, PFM reader, VTK I/O and analytic phantoms are reused from the validated raytracer
(../02 - Claude Code Glowbox Raytracing/tools).
"""
import os, sys, shutil, subprocess, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # 03 - Claude Code Glowbox Tomography
BASE = os.path.dirname(ROOT)
RT = os.path.join(BASE, '02 - Claude Code Glowbox Raytracing')
sys.path.insert(0, os.path.join(RT, 'tools'))
from glowbox import *            # noqa: F401,F403  (Camera, standard_cameras, read_pfm, cell_centres, fields ...)
from vtkio import read_vtk, write_vtk  # noqa: F401

R18 = os.path.join(RT, 'CudaRaytracer18.exe')
R04 = os.path.join(ROOT, 'CudaTomography04.exe')
RUNS = os.path.join(HERE, 'runs'); FIGS = os.path.join(HERE, 'figures')
os.makedirs(RUNS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)


def fresh(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        p = os.path.join(d, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return d


def run(args, cwd, log, timeout=3600):
    t = time.time()
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    with open(os.path.join(cwd, log), 'w') as f:
        f.write(p.stdout + p.stderr)
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-2000:])
        raise RuntimeError(f'{args[0]} failed ({p.returncode}), see {os.path.join(cwd, log)}')
    return p.stdout, time.time() - t


def render(cams, vtk, outdir, rays=1, extra=()):
    """Renders `vtk` with R18 into outdir/Render_Camera_<c>_F0.pfm (pinhole cameras by default)."""
    os.makedirs(outdir, exist_ok=True)
    conf = os.path.join(outdir, 'render.conf')
    write_conf(conf, cams, vtk, rays=rays,
               extra=['RP_OutputFileName Render_Camera_<Camera>_F<Frame>', 'RP_SaveFloatImages 1',
                      'RP_SavePreviewBMP 1', 'RP_TextureFiltering SOFTWARE', 'RP_RandomSeed 1337'] + list(extra))
    out, t = run([R18, 'render.conf'], outdir, 'render.log')
    return t


def write_tomo_conf(path, cams, rp):
    """rp: dict of RP_* keys (values are written verbatim); the camera block uses the R18 CP_* keys."""
    lines = [f'Glowbox_CameraCount {len(cams)}']
    for k, v in rp.items():
        if v is None: continue
        if isinstance(v, (list, tuple, np.ndarray)): v = ' '.join(f'{x:.10g}' if isinstance(x, float) else str(x) for x in v)
        lines.append(f'{k} {v}')
    for i, c in enumerate(cams):
        lines += [''] + c.conf_lines(i)
    with open(path, 'w', newline='') as f:
        f.write('\n'.join(lines) + '\n')


def tomo(cams, rp, cwd, name='tomo', timeout=7200):
    conf = name + '.conf'
    write_tomo_conf(os.path.join(cwd, conf), cams, rp)
    return run([R04, conf], cwd, name + '.log', timeout=timeout)


def read_quality(csv):
    import csv as _csv
    with open(csv) as f:
        rows = list(_csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def quality(x, g, pad=5):
    """Same definitions as R04 (Q, NRMSE, scaled NRMSE) on arrays [z, y, x]."""
    s = (slice(pad, -pad if pad else None),) * 3
    x = x[s].astype(np.float64); g = g[s].astype(np.float64)
    sxg, sxx, sgg = (x * g).sum(), (x * x).sum(), (g * g).sum()
    a = sxg / sxx
    return {'Q': sxg / np.sqrt(sxx * sgg), 'NRMSE': np.sqrt(((x - g) ** 2).sum() / sgg),
            'NRMSE_scaled': np.sqrt(((a * x - g) ** 2).sum() / sgg), 'scale': a}
