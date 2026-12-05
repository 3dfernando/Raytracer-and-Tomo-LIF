# Glowbox raytracer R18

A CUDA volume renderer for emission (and optional refraction) tomography test images. It's based on R17 by
F. Zigunov and J. Charonko. See `CHANGES.md` for every change and the reason for it, and `validation/VALIDATION.md`
for the evidence.

## Build (no Visual Studio IDE)

```
build.bat        (cmd)    or    sh build.sh   (Git Bash)
```

This needs `nvcc` (tested with CUDA 11.8) and MSVC's `cl.exe` on the PATH; nvcc uses it as the host compiler.
Change `-arch=sm_86` to match your GPU.

## Run

```
CudaRaytracer18 [config.conf]       (default: Arguments.conf)
```

`Arguments.conf` is an example that renders `../01 - Original Glowbox Raytracing/00 - Ground Truth.vtk` into
`Renders/`.

## Outputs (per frame)

| File | Contents |
|---|---|
| `<name>.pfm` | 32-bit float image: the mean emission line integral (emission units × m). Rows are stored bottom-up, as the PFM standard requires; CImg and `tools/glowbox.read_pfm` handle that. |
| `<name>.bmp` | 8-bit preview. All cameras of a frame share one scale, given in `Render_F<n>_Summary.txt`. |
| `Render_CameraGeometry.txt` | Exact camera geometry used for the renders. |

## Grid convention (shared with the tomography code from now on)

The box has centre O, size L and N voxels. Voxel *i* is a cell centred at **O − L/2 + (i + 0.5)·L/N**, and the box
faces are the outer cell faces. The linear index is `i + Nx·(j + Ny·k)`. VTK `X/Y/Z_COORDINATES` hold these cell
centres.

## Phantoms

```
python tools/make_phantom.py helix   helix.vtk  --n 256 --size 0.1
python tools/make_phantom.py blobs   blobs.vtk  --n 128
python tools/make_phantom.py uniform box.vtk    --n 64 --size 0.08 0.06 0.05 --centre 0.01 -0.005 0.008
```

`tools/glowbox.py` has exact projections for the uniform and blob phantoms, and quadrature projections for the helix.
