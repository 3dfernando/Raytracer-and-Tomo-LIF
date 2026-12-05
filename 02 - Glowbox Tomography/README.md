# Glowbox tomography R04

This solver does emission tomography with ART, MART, SART and SMART. SART and SMART run on the GPU; ART and MART run as
sequential CPU row-action methods. It is a rewrite of R03 by F. Zigunov and J. Charonko, and it uses the same grid and
forward model as the validated raytracer `../02 - Claude Code Glowbox Raytracing` (R18).

- `CHANGES.md` lists every change and the reason for it.
- `validation/VALIDATION.md` has the evidence.

## Build (no Visual Studio IDE)

```
build.bat      (cmd)     or     sh build.sh     (Git Bash)
```

This needs `nvcc` (tested with CUDA 11.8) and MSVC `cl.exe`. Change `-arch=sm_86` to match your GPU.

## Run

```
CudaTomography04 [config.conf]        (default: Arguments.conf)
```

`Arguments.conf` documents every key, and reconstructs the validation helix renders.

- **Inputs:**
  - one image per camera and frame (`RP_CameraFileName`, tokens `<Camera>` and `<Frame>`, both 0-based);
  - camera geometry from the `CP_*` keys (RAYTRACE), or from a DaVis model file (`RP_CameraModel MODELFILE file`).
- **Outputs:**
  - `RP_BoxOutputFile` (VTK, cell-centred coordinates);
  - `RP_QualityLogFile` (CSV with one row per iteration: Q, NRMSE and per-camera reprojection error).

## Recommended settings

| Situation | Settings |
|---|---|
| Default | `SMART`, λ = 1, 20–50 iterations, `RP_Subsets CAMERA` |
| Noisy images | Add `RP_Blur 1` (σ in voxels, applied between iterations). Or stop early: watch Q or the reprojection error in the CSV. |
| Sign-changing fields, or linear behaviour required | `SART`, λ = 1 |
| Cameras with different sensitivity (one camera's reprojection error much higher than the others) | Run a few bright frames with `RP_GainEstimation REPROJECTION`, then paste the printed `CP_ImageGain` lines into the config with `RP_GainEstimation NONE` (CHANGES.md F7) |
| Comparison with R03 | `ART` or `MART` with `RP_PixelOrder`. These are slow (single-threaded) but exact row-action methods. |

## Validation suite

```
python validation/run_validation.py [P Q R D N]
```

- **P:** the projector against R18, plus the adjoint test.
- **Q:** quality of the four algorithms.
- **R:** comparison with R03.
- **D:** DaVis models.
- **N:** number of cameras and image noise.

The suite renders its own test data with R18, from analytic phantoms.

## Tools

`tools/vtk_viewer.html` is a self-contained volume viewer: double-click it, then drop in a `.vtk` file. It needs no
installation or internet, just a browser with WebGL2.

- **Views:** a 3D view (maximum intensity, emission–absorption, isosurface, or slice planes only) and three linked
  orthogonal slices. Click or drag in a slice to move the other two; the mouse wheel steps the slice.
- **Other controls:** colour window, clip box, PNG export, and a value and coordinate readout.
- **Files it reads:** legacy VTK, BINARY or ASCII, RECTILINEAR_GRID or STRUCTURED_POINTS, as written by R03, R04, R18
  and ParaView.
- **Demo:** open `vtk_viewer.html#demo` to see the analytic helix.

`tools/make_davis_calibration.py` writes DaVis-format pinhole and polynomial calibration files that reproduce R18
cameras. Use them to test the MODELFILE path against known geometry.
