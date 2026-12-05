# R04 validation report

Reproduce with `python validation/run_validation.py [P Q R D C N]`. The whole suite takes about 1 h on an RTX 3060
Laptop GPU; the R03 runs and the sequential ART/MART runs take most of that time.
- Raw numbers: `results.json`.
- Logs and volumes: `runs/`.
- Figures: `figures/`.

## Test setup

- **Input images.** CUDA_Raytracer_R18 renders (validated in `../02 - Claude Code Glowbox Raytracing/validation`) of
  analytic phantoms sampled on a **256³** grid, in a 0.1 m box. They are saved as float PFM. The reconstruction grid is
  **128³** (voxel 0.78 mm), so the test is not an "inverse crime": the data were not produced by the solver's own
  discretization.
- **Phantoms.**
  - The **helix** is the analytic form of `00 - Ground Truth.vtk`: a dense field with 5 lobes.
  - The **blobs** are three Gaussians with σ = 4, 3 and 2 mm: a sparse field.
- **Cameras.**
  - Standard: 4 pinhole cameras, 512² pixels (0.34 mm per pixel at the centre), at 1.32 m. Their (azimuth, elevation)
    are (30°, 22°), (125°, 22°), (215°, −30°) and (300°, −30°).
  - Axial (tests D and C): 4 cameras on one side, 30° from the z axis, as in a typical tomo-PIV setup.
- **Metrics** are computed against the 128³ analytic field with 5 voxels of padding:
  - Q = Σxg/√(Σx²Σg²) (Elsinga et al. 2006);
  - NRMSE = ‖x − g‖/‖g‖, in absolute units, with no rescaling;
  - NRMSE_scaled: the same after the best scaling of x;
  - reprojection error ‖b − Ax‖/‖b‖ per camera.
- **R03** gets the same data. It is compiled from `reference/Tomography_R03.cpp` (`validation/_bin`).
  - Its native input scale is absolute image × 256, since it divides pixels by 256.
  - Because it computes on a node grid but writes cell-centred VTK coordinates (CHANGES C2), its Q is evaluated both
    ways. The two differ by at most 0.004.

## P. Projector

| Check | Result |
|---|---|
| R04 `FORWARD` vs R18 render, blobs 128³, 4 cameras | rms 2.7e-8, max 1.5e-6 (relative to the image max) |
| R04 `FORWARD` vs R18 render, helix 256³ | rms 7.0e-8, max 5.7e-6 |
| Adjoint ⟨Ax,y⟩ vs ⟨x,Aᵀy⟩, cube 128³ | relative difference 1.1e-9 |
| Adjoint, offset rectangular box 96×64×80 | 7.1e-9 |
| Σ row sums (chord lengths) vs Σ column sums | 2.5e-10 and 7.3e-9 |

The tomography's forward model is the raytracer's model to float precision: same grid convention, same rays, same
quadrature. Its back projection is the exact transpose. Figure: `P_forward_helix.png`.

## Q. Reconstruction quality, 4 standard cameras

| Phantom | Algorithm | Iterations, λ | Q | NRMSE | NRMSE scaled | Reprojection | Time per iteration |
|---|---|---|---|---|---|---|---|
| blobs | SART | 50, 1.0 | 0.958 | 0.310 | 0.286 | 0.040 | 0.11 s (GPU) |
| blobs | **SMART** | 50, 1.0 | **1.000** | **0.0095** | 0.0076 | 0.0002 | 0.11 s (GPU) |
| blobs | ART | 10, 0.5 | 0.966 | 0.274 | 0.257 | 0.036 | 6.2 s (CPU) |
| blobs | MART | 10, 1.0 | 0.998 | 0.061 | 0.059 | 0.003 | 8.3 s (CPU) |
| helix | SART | 50, 1.0 | 0.798 | 0.603 | 0.602 | 0.011 | 0.12 s |
| helix | **SMART** | 50, 1.0 | **0.826** | **0.564** | 0.564 | 0.004 | 0.11 s |
| helix | ART | 10, 0.5 | 0.798 | 0.603 | 0.603 | 0.019 | 6.3 s |
| helix | MART | 10, 1.0 | 0.823 | 0.568 | 0.568 | 0.025 | 10.6 s |

- **Blobs (sparse) are recovered almost exactly** by the multiplicative algorithms, in absolute units. SMART's NRMSE
  without any rescaling is 0.95%.
- **The helix is limited by the data, not by the solver.** With 4 views, a dense field is badly under-determined: the
  reprojection error is about 1%, yet Q is only 0.83. Test N shows that Q goes to 1 as cameras are added. The
  artefacts in `Q_helix_slices.png` are the usual limited-view streaks.
- **Multiplicative beats additive** here (positivity plus implicit sparsity). SMART on the GPU matches or beats
  sequential MART and is 75–95× faster per iteration.

Figures: `Q_*_convergence.png`, `Q_*_slices.png`.

## R. R03 vs R04, same data (standard cameras, RAYTRACE model, RASTER order)

| Phantom | Solver and setting | Q (R03: node grid / VTK coords) | NRMSE scaled | Time |
|---|---|---|---|---|
| helix | R03 MART γ 0.1, 4 it, blur 1 (shipped `Arguments.conf`) | 0.793 / 0.792 | 0.610 | 26 s |
| helix | R03 same, but fed the 8-bit BMP previews | 0.792 / 0.792 | 0.611 | 25 s |
| helix | R03 MART γ 0.1, 10 it | 0.819 / 0.818 | 0.574 | 58 s |
| helix | R03 MART γ 1, 2 it | **0.599** / 0.598 (max 1.2e5) | 0.801 | 12 s |
| helix | R03 ART γ 0.5, 10 it | 0.800 / 0.800 | 0.600 | 52 s |
| helix | R04 MART γ 1, 10 it | 0.823 | 0.568 | 105 s |
| helix | R04 ART γ 0.5, 10 it | 0.798 | 0.603 | 63 s |
| helix | **R04 SMART γ 1, 50 it** | **0.826** | **0.564** | **8 s** |
| blobs | R03 shipped settings | 0.982 / 0.981 | 0.189 | 26 s |
| blobs | R03 MART γ 0.1, 10 it | 0.998 / 0.997 | 0.065 | 58 s |
| blobs | R03 MART γ 1, 2 it | **0.657** / 0.657 | 0.754 | 14 s |
| blobs | R03 ART γ 0.5, 10 it | 0.976 / 0.977 | 0.217 | 53 s |
| blobs | R04 MART γ 1, 10 it | 0.998 | 0.059 | 88 s |
| blobs | **R04 SMART γ 1, 50 it** | **1.000** | **0.0076** | **7 s** |

**What this shows, honestly.**
- In RAYTRACE mode with a well-chosen γ, R03 reconstructs almost as well as R04. The grid-convention mismatch (C2)
  costs at most 0.004 in Q here.
- R03's MART needs heavy under-relaxation. At γ = 1 it degrades badly (Q 0.60 and 0.66; voxels up to 1.2e5), because
  each voxel is corrected once per *sample* rather than once per ray (C4). R04's MART is stable at the textbook γ = 1.
- R04 SMART gives the best quality in the shortest time: 7–8 s against 58 s for the best R03 run. R04's sequential
  ART/MART are slower than R03's (about 6–10 s against 5–6 s per iteration) because they are single-threaded on
  purpose (C3, and test C below).

Figures: `R_helix_R03_vs_R04.png`, `R_blobs_R03_vs_R04.png`.

## D. DaVis camera models in R04 (synthetic calibrations of the R18 cameras)

`tools/make_davis_calibration.py` writes the R18 cameras as a DaVis pinhole file, which is exact, and as a DaVis
polynomial file. The polynomial file is a 3rd-order fit on 11 planes, written in **descending** z as DaVis does.

| Cameras | Model | Forward vs R18 render, rms / max | Line-of-sight curvature | SMART 30 it Q | ‖x − x_RAYTRACE‖/‖x_RAYTRACE‖ |
|---|---|---|---|---|---|
| standard | RAYTRACE | 7.0e-8 / 5.7e-6 | – | 0.8240 | 0 |
| standard | PINHOLE | 8.1e-8 / 5.7e-6 | 0.0000 vox | 0.8240 | 1.2e-6 |
| standard | POLYNOMIAL (fit ±55 mm, residual 0.009 px) | 9.8e-4 / 3.6e-2 | 1.0–4.6 vox | 0.8238 | 3.8e-2 |
| axial | RAYTRACE | 5.4e-8 / 1.6e-6 | – | 0.8582 | 0 |
| axial | PINHOLE | 8.3e-8 / 2.1e-6 | 0.0000 vox | 0.8582 | 1.4e-6 |
| axial | POLYNOMIAL (fit ±85 mm, residual 0.013 px) | 6.8e-5 / 8.6e-4 | 0.017 vox | 0.8582 | 1.2e-3 |
| axial | PINHOLE, `RP_PixelCenterOffset 0.5` | – | – | 0.8565 | 6.4e-2 |
| standard | PINHOLE, `RP_PixelCenterOffset 0.5` | – | – | 0.8216 | 8.7e-2 |

- **The pinhole path is exact.** Newton inversion plus the ray fit reproduces RAYTRACE to 1e-6.
- **The polynomial path is accurate where the polynomial is valid.**
  - The standard cameras view the box nearly edge-on to the z planes (22–30° elevation). Their lines of sight
    therefore reach far outside the calibrated XY region, the cubic is extrapolated there, and the reconstructed line
    of sight bends by up to 4.6 voxels.
  - R04 now reports this. It prints the curvature, and a warning with the number of rays whose inverted points fall
    outside the normalized polynomial domain (|s|, |t| > 1).
  - This is a limitation of z-plane polynomial calibrations themselves. Widening the fit makes the cubic residual grow
    to 1.8 px at ±200 mm. For the realistic axial geometry, the polynomial path matches RAYTRACE to 0.1%.
- **The pixel convention matters.** A half-pixel error in `RP_PixelCenterOffset` changes the volume by 6–9% and costs
  0.002 in Q. The DaVis convention (pixel centre at integer or at +0.5) is **not verified**. The default of 0 assumes
  integer pixel centres. Confirm it with a known calibration target before trusting fine detail.

## C. R03 with the same DaVis files, and repeatability (axial cameras)

| Solver | Camera model | Q |
|---|---|---|
| R03 MART γ 0.1, 10 it | RAYTRACE | 0.859 |
| R03 | PINHOLE | 0.857 |
| R03 | **POLYNOMIAL, planes in DaVis order (descending z)** | **0.817** (VTK coords 0.813) |
| R03 | POLYNOMIAL, same planes sorted ascending | 0.857 |
| R04 MART γ 1, 10 it | RAYTRACE / PINHOLE / POLYNOMIAL (descending file) | 0.857 / 0.857 / 0.857 |

- **The plane-ordering bug (CHANGES C1) is confirmed and measured.** With planes in the order DaVis writes them, R03
  extrapolates from the first two planes and loses 0.04 in Q, more than 10% image noise costs SMART with blur (0.824 to 0.793, test N). Sorting the file alone fixes R03 in this test.
- **R04 gives the same result for all three camera models.**

| Same run repeated twice | Voxels that differ | Max difference / max | rms difference |
|---|---|---|---|
| R03 MART, RAYTRACE, 2 it | **100%** | **0.17** | **7.5e-2** |
| R04 MART (sequential CPU) | 0% (bit-identical) | 0 | 0 |
| R04 SMART (GPU) | 82% | 1.7e-6 | – |

R03's unsynchronized parallel row action (CHANGES C3) makes repeated runs differ by 7.5% rms, which is larger than many
of the algorithm differences above. R04 MART is bit-identical. R04 SMART differs only at float-rounding level, because
the GPU's atomic additions happen in varying order.

## N. Number of cameras and image noise (R04)

**Camera count** (cameras on a Fibonacci sphere, elevation within ±53°, 30 iterations):

| Cameras | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| helix SART | 0.655 | 0.856 | 0.928 | 0.987 | 0.999 |
| helix SMART | 0.680 | 0.883 | 0.961 | 0.995 | 0.999 |
| blobs SART | 0.741 | 0.978 | 0.998 | 1.000 | 1.000 |
| blobs SMART | 0.862 | 1.000 | 1.000 | 1.000 | 1.000 |

Q goes to 1 as the problem becomes well determined. This is the strongest end-to-end check: the solver converges to
the true volume when the data allow it, so the remaining 4-camera error comes from the data, not the solver. Figure:
`N_cameras.png`.

**Gaussian image noise** (σ relative to the image maximum; helix, 4 standard cameras, 30 iterations):

| Noise | SART, final (best) | SART + blur 1, final | SMART, final (best, at iteration) | SMART + blur 1, final |
|---|---|---|---|---|
| 0 | 0.793 | 0.781 | 0.824 | 0.824 |
| 1% | 0.789 | 0.779 | 0.815 (0.816, it 15) | 0.824 |
| 3% | 0.774 | 0.774 | 0.784 (0.807, it 4) | 0.824 |
| 10% | 0.669 (0.705, it 6) | 0.748 | 0.562 (0.771, it 1) | 0.793 (best 0.810, it 20) |

- **Unregularized SMART fits the noise.** Q peaks early and then falls (semi-convergence).
- **The true-Gaussian blur between iterations (C9) removes most of that loss.** With σ = 1 voxel, SMART holds
  Q ≥ 0.79 even at 10% noise.
- **With noisy data, use `RP_Blur`, or stop early.** The reprojection error in the CSV log is a usable stopping guide.

## Not covered

- A real DaVis calibration with real images. The synthetic files test the code paths, not the pixel-centre convention
  of DaVis (D).
- Refraction (the R18 IOR mode). The tomography assumes straight rays.
- Lens blur. All test renders use pinhole cameras (f/1e6). R18 can render finite apertures to test that robustness.
