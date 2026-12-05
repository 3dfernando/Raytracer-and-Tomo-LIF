"""Minimal reader/writer for the Glowbox VTK format (legacy v2.0, BINARY, RECTILINEAR_GRID, big-endian float32)."""
import numpy as np

def read_vtk(path):
    """Returns (coords dict {'x','y','z'}, fields dict name->array[z,y,x])."""
    with open(path, 'rb') as f:
        data = f.read()
    pos = 0
    def line():
        nonlocal pos
        end = data.index(b'\n', pos)
        s = data[pos:end].decode('ascii', 'replace').strip()
        pos = end + 1
        return s
    hdr = [line() for _ in range(4)]
    assert 'vtk' in hdr[0].lower() and hdr[2].upper() == 'BINARY' and 'RECTILINEAR_GRID' in hdr[3].upper(), hdr
    dims = None; coords = {}; fields = {}
    while pos < len(data):
        s = line()
        if not s:
            continue
        w = s.split()
        k = w[0].upper()
        if k == 'DIMENSIONS':
            dims = tuple(int(v) for v in w[1:4])
        elif k.endswith('_COORDINATES'):
            n = int(w[1]); ax = k[0].lower()
            coords[ax] = np.frombuffer(data, '>f4', n, pos).astype(np.float64); pos += 4 * n
        elif k == 'SCALARS':
            name = w[1]
            line()  # LOOKUP_TABLE
            n = dims[0] * dims[1] * dims[2]
            fields[name.upper()] = np.frombuffer(data, '>f4', n, pos).reshape(dims[2], dims[1], dims[0]).astype(np.float32); pos += 4 * n
    return coords, fields

def write_vtk(path, x, y, z, fields, description='Glowbox phantom'):
    """fields: dict name -> array shaped [z,y,x]. Coordinates are written as given (cell centres)."""
    with open(path, 'wb') as f:
        f.write(b'# vtk DataFile Version 2.0\n')
        f.write((description + '\n').encode())
        f.write(b'BINARY\nDATASET RECTILINEAR_GRID\n')
        f.write(f'DIMENSIONS {len(x)} {len(y)} {len(z)}\n'.encode())
        for name, c in (('X', x), ('Y', y), ('Z', z)):
            f.write(f'{name}_COORDINATES {len(c)} float\n'.encode())
            f.write(np.asarray(c, '>f4').tobytes()); f.write(b'\n')
        f.write(f'POINT_DATA {len(x)*len(y)*len(z)}\n'.encode())
        for name, a in fields.items():
            assert a.shape == (len(z), len(y), len(x))
            f.write(f'SCALARS {name} float\nLOOKUP_TABLE default\n'.encode())
            f.write(np.ascontiguousarray(a, '>f4').tobytes()); f.write(b'\n')
