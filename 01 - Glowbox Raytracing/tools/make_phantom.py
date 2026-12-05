"""Writes Glowbox VTK phantoms on the cell-centred grid (see CUDA_Raytracer_R18.cu header).

Examples:
  python tools/make_phantom.py helix   helix.vtk  --n 256 --size 0.1
  python tools/make_phantom.py blobs   blobs.vtk  --n 128 --size 0.1 --centre 0 0 0
  python tools/make_phantom.py uniform box.vtk    --n 64 --size 0.08 0.06 0.05 --centre 0.01 -0.005 0.008
Add --with-ior to also write an IOR field of zeros (needed only by the old R17 renderer).

Phantoms:
  helix   : E = 2 sin^2(250 r) exp(-(r/0.02)^5) [1 + cos(5 theta + 250 z)]   (analytic form of '00 - Ground Truth.vtk',
            evaluated at the true cell centres; the original file was evaluated half a voxel off its coordinates)
  blobs   : three isotropic Gaussians (tools/glowbox.py, used by validation test B); exact projections available
  uniform : emission = 1; projections are chord lengths
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glowbox import cell_centres, helix_field, gaussian_field
from vtkio import write_vtk

BLOBS = [(0.000, 0.000, 0.000, 0.004, 1.0), (0.020, 0.010, -0.015, 0.003, 0.7), (-0.015, -0.020, 0.018, 0.002, 1.5)]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['helix', 'blobs', 'uniform'])
    ap.add_argument('output')
    ap.add_argument('--n', type=int, nargs='+', default=[128], help='voxels (1 value or nx ny nz)')
    ap.add_argument('--size', type=float, nargs='+', default=[0.1], help='box size [m] (1 or 3 values)')
    ap.add_argument('--centre', type=float, nargs=3, default=[0, 0, 0], help='box centre [m]')
    ap.add_argument('--with-ior', action='store_true')
    a = ap.parse_args()
    n = a.n * 3 if len(a.n) == 1 else a.n
    size = a.size * 3 if len(a.size) == 1 else a.size
    x, y, z = (cell_centres(n[i], size[i], a.centre[i]) for i in range(3))
    if a.kind == 'helix': E = helix_field(x, y, z)
    elif a.kind == 'blobs': E = gaussian_field(x, y, z, BLOBS)
    else: E = np.ones((n[2], n[1], n[0]))
    fields = {'EMISSION': E.astype(np.float32)}
    if a.with_ior: fields['IOR'] = np.zeros_like(fields['EMISSION'])
    write_vtk(a.output, x, y, z, fields, description=f'Glowbox {a.kind} phantom (cell-centred grid)')
    print(f'Wrote {a.output}: {n[0]}x{n[1]}x{n[2]}, size {size}, centre {a.centre}, range [{E.min():.4g}, {E.max():.4g}]')
