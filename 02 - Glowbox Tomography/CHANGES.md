# Glowbox tomography: changes from R03 to R04

- **Base:** `00 - Original Glowbox Tomography/Tomography_R03.cpp`. A copy is in `reference/`; R03 line numbers below refer to it.
- **New:** `CUDA_Tomography_R04.cu`. It is a rewrite: the structure, parameter names and file formats of R03 are kept, and most of the numerics are new.
- **Full diff:** `CHANGES_R03_to_R04.diff` (`diff -u`, about 3100 lines). Because this is a rewrite, the per-item notes below are easier to follow than the raw diff.
- **Evidence:** `validation/VALIDATION.md`. Test IDs (P, Q, R, D, C, N) refer to the sections there.

The existing config files still work. Every R03 key keeps its meaning, with three exceptions:
- the `RP_Blur` kernel is now a true Gaussian (C9);
- images are no longer divided by a fixed 256 (C6; use `RP_ImageScale 0.00390625` to reproduce R03 exactly);
- the default algorithm is SART, because R03 had no default.

---

## 1. Correctness fixes

### C1. Polynomial calibration planes are sorted by z
- **R03:** `InterpolatePolynomialParameters` (l.363–433) searched for the first plane with `zPosition > z`, which assumes the planes are in ascending z.
  - DaVis exports them in *descending* z: `PolynomialCalibration.conf` has 0, −5 … −50 mm.
  - So every z inside the calibrated range was treated as "before the first plane". It was **extrapolated** from planes 1–2 (0 and −5 mm), and planes 3–11 were never used.
  - For your box (z −35 … −10 mm), that means extrapolating 5–30 mm beyond the two planes that were used.
- **R04:** `ReadCameraModelFile` sorts the planes by z. `InterpolatePolynomialParameters` brackets z correctly and extrapolates only outside the calibrated range, and prints a warning when it does.
- **Why:** this was the largest error in R03 for DaVis polynomial calibrations. It affects only the POLYNOMIAL model. The pinhole model has no planes.
- **Evidence:**
  - Test C, same synthetic calibration and the same data. R03 with the planes in DaVis order (descending z) gives Q 0.817. Given the same planes sorted ascending, it gives 0.857, the same as its pinhole and RAYTRACE results (0.857 and 0.859).
  - Test D. R04 reproduces its RAYTRACE reconstruction through the descending-order file to 0.12%, with Q 0.8582 for both.

### C2. One grid convention, shared with CUDA_Raytracer_R18
- **R03:**
  - The solver placed voxel *i* at `BoxMin + i·L/(N−1)`, a node grid (`interpolateTexture_TomoReconstruction` l.1374; `PrecomputeCameraToWorldFunction` l.534, 556, 560; z planes l.1662).
  - `SaveVTK` wrote the coordinates `BoxMin + (i+0.5)·L/N` (l.1219–1231), a cell grid.
  - The renderer used the cell grid. The written volume was therefore stretched by N/(N−1) and shifted by up to half a voxel relative to what was computed.
- **R04:** cell-centred everywhere, the same as R18:
  - voxel *i* is centred at `O − L/2 + (i+0.5)·L/N`;
  - values are interpolated trilinearly between centres and clamped in the outer half voxel (`TrilinearWeights`);
  - `SaveVTK` writes exactly those centres.
- **Evidence:** test P. The R04 forward projection of a volume equals the R18 render of that same volume to 3e-8 to 7e-8 rms (float precision).

### C3. Race-free parallel updates
- **R03:** `traceRays_TomoReconstruction` (l.1481–1485) runs the row-action ART/MART loop with `#pragma omp for` over pixels. All threads read and write the shared `boxEmission` without synchronization:
  - updates are lost or interleaved, so results vary from run to run;
  - `schedule(static, num_threads)` interleaves the pixel list, so the BRIGHTNESS and RANDOM orders are not followed.
- **R04:**
  - **ART/MART** (`SequentialIteration`) run truly sequentially, single-threaded and deterministic, in the requested order. Row action is sequential by definition.
  - **SART/SMART** (new, C11) are the parallel algorithms. The GPU back projection uses `atomicAdd` (`kBack`).
- **Evidence:** test C, two identical runs of each solver.
  - R03: **every voxel differs**, by 7.5% rms and up to 17% of the maximum.
  - R04 MART: bit-identical.
  - R04 SMART: differs by at most 1.7e-6 of the maximum, because floating-point atomic additions on the GPU happen in varying order. That is float rounding, not a race.
  - The adjoint test (P) confirms that the back projection is the exact transpose of the forward projection (relative difference 1e-9).

### C4. De-duplicated system-matrix rows (ART/MART)
- **R03:** each *sample* along the ray updated its 8 neighbouring voxels separately (l.1590–1636).
  - With a step of half a voxel, each voxel is touched by 4–8 samples per ray, so it was corrected 4–8 times.
  - For ART, the correction uses ‖a‖² summed over the samples, which is smaller than the true squared row norm ‖Σa‖². Together these over-relax by roughly the number of samples per voxel.
  - For MART, the per-sample corrections compound.
- **R04:** the samples of a ray are first accumulated into one row `a_ij = Σ_samples w·h` (dense scratch array, `SequentialIteration`). Then each voxel of the row is updated **once**:
  - ART: `x_j += λ (b_i − a_i·x) a_ij / ‖a_i‖²`, which is Kaczmarz.
  - MART: `x_j *= (b_i / a_i·x)^(λ a_ij / max a_i)`, the standard MART.
- **Evidence:** test R (R03 vs R04, same data).
  - At γ = 1, R03 MART reaches Q 0.60 (helix) and 0.66 (blobs), with voxel values up to 1.2e5 against a true maximum of about 4. R04 MART at γ = 1 reaches 0.823 and 0.998.
  - R03 only works with strong under-relaxation. With γ = 0.1 and 10 iterations it reaches Q 0.819 and 0.998, close to R04.

### C5. Correct path weights for oblique rays (POLYNOMIAL / PINHOLE models)
- **R03:** for the DaVis models, the ray was sampled once per voxel z plane with weight `StepSize = GridDelta.z` (l.1890, 1660–1700). That is the *vertical* spacing, so a ray at angle θ to z had its path length underestimated by cos θ.
  - Pixels of oblique cameras were therefore under-weighted relative to straight ones.
  - Points whose (x, y) fell outside the box were also simply skipped (l.1684), so a ray leaving through a side face was truncated at the last full plane.
- **R04:** every camera model is reduced to one straight ray per pixel (`BuildRays`, C7). The ray is clipped to the box (`ClipToBox`) and integrated with the same midpoint rule as R18. The weights are true path lengths, and each row sums to the chord length (test P: Σ row sums = Σ column sums to 3e-10).
- **Measured effect:** small in this test. With the cameras at 30° (test C), R03's sorted-polynomial and pinhole results (Q 0.857) are within 0.002 of its RAYTRACE result (0.859). The fix is mainly about consistency and absolute scale; it is not a large quality gain here.

### C6. Images in absolute units; no hidden factor of 256
- **R03:** the pixel values were divided by a hard-coded 256 (l.1593, 1611, 1704, 1725), which assumes 8-bit images.
- **R04:**
  - The default input is the float PFM written by R18, in absolute units.
  - `RP_ImageScale` multiplies the pixel values; `RP_ImageThreshold` zeroes values below a threshold.
  - BMP and other 8-bit formats still load through CImg.
- **Why:** an 8-bit input limits the projections to about 1/255 precision, and R17-style per-camera normalization makes them mutually inconsistent (see the R18 CHANGES, C1). With absolute images, the reconstruction comes out in physical units: NRMSE without rescaling is 0.95% for the blobs (test Q).

### C7. Exact inversion of the DaVis camera models
- **R03:** `PrecomputeCameraToWorldFunction` (l.525–680) fitted an inverse polynomial (3rd order for polynomial, 2nd order for pinhole) to only **16 points** (a step of 32 voxels on a 128 grid; l.541–544).
  - 16 points for 10 unknowns leaves the fit poorly conditioned away from those points.
  - A quadratic is not the inverse of a perspective projection.
- **R04:** `InvertAtPlane` solves the forward model exactly: Newton's method with a central-difference Jacobian, to 1e-7 px, at `RP_RayFitPlanes` (default 5) z planes spanning the box.
  - A least-squares line through these points gives the ray.
  - The deviation of the points from the line, which measures the curvature of the DaVis line of sight, is printed in voxels.
  - So are the rays whose points leave the normalized polynomial domain |s|, |t| ≤ 1, where the polynomial is extrapolated.
- **Evidence:** test D. A synthetic pinhole calibration of the R18 cameras gives the same reconstruction as RAYTRACE to 1.2e-6.

### C8. Image size check
- **R03** (l.1929): `if ((H != h) && (W != w))`. An image with only one dimension different was accepted with the wrong size, so the pixel indexing went wrong.
- **R04** (`LoadFrameImages`): the image size is always used, and any mismatch with `CP_ImageWidth/HeightPixels` is reported.

### C9. True Gaussian blur, separable, on the GPU
- **R03** (`blurVolume`, l.1767–1842):
  - The weights were `exp(−0.5·n/R)`, linear in n rather than n². This is not a Gaussian and not symmetric: n = −R gets weight e^0.5 and n = +R gets e^−0.5.
  - Each blur therefore **shifted** the volume by a fraction of a voxel towards −x, −y, −z, and the shifts accumulated over the iterations.
  - The radius was 2σ, and the cost was O(R³) per voxel.
- **R04** (`BlurVolume`, `kBlurAxis`):
  - weights `exp(−n²/2σ²)`, radius ⌈3σ⌉, three separable 1-D passes, renormalized at the edges;
  - applied between iterations, and after the last one only if `RP_BlurLastIteration 1`, so the final volume stays consistent with the data;
  - `RP_Blur` is still σ in voxels.
- **Evidence:** test N. With 10% image noise, blur σ = 1 raises the final SMART Q from 0.56 to 0.79.

### C10. Robustness
- **Exit codes:** errors return `EXIT_FAILURE` (R03 returned 0 even on failure: l.1869, 1952).
- **Config file:** the name can be given on the command line.
- **Parser:**
  - comments (`//`, `#`), CRLF, tabs and repeated spaces are accepted;
  - values that don't parse are reported with their line number, instead of throwing;
  - file names may contain spaces: the whole rest of the line is used. R03 kept only the first word (`words[1]`, l.1144–1148 and the other file keys), so `E:\02 - Fishtank\...` became `E:\02`. In the validation run, R03 then failed to open the image and still exited with code 0.
  - R03's `catch (exception e) { printf(e.what()); }` (l.1948–1950) is replaced; it used the message as a format string.
- **VTK writer:** `SaveVTK` byte-swaps a copy. R03 swapped `boxEmission` in place (l.1257) and leaked the coordinate arrays (l.1215–1217).
- **No Eigen dependency:** the least-squares inverse fit is gone (C7).
- **MART NaN/Inf guard:** R03 reset NaN/Inf voxels to 1 (l.1632, 1748), which silently injected emission. In R04 the update is bounded instead: the ratio is limited to [1e-6, 1e6], and a zero projection with a nonzero measurement is skipped.

---

## 2. New features

### F1. SART and SMART on the GPU (C11)
- **SART:** `x_j += λ Σ_i a_ij (b_i − p_i)/L_i / Σ_i a_ij`, with L_i = Σ_j a_ij, the chord length.
- **SMART:** `x_j *= exp(λ Σ_i a_ij log(b_i/p_i) / Σ_i a_ij)`.
- Both use ordered subsets, one per camera (`RP_Subsets CAMERA`, default), or all cameras together (`RP_Subsets ALL`).
- **Speed:** about 0.11 s per iteration for 4 × 512² pixels into 128³ voxels on an RTX 3060 Laptop GPU, 55–95× faster per iteration than sequential ART/MART (test Q).
- **Quality:** SMART reaches the highest Q of the four algorithms on both phantoms (test Q). ART and MART remain available.

### F2. Initialization (`RP_Initialization AUTO|UNIFORM|MLOS`, `RP_InitialValue`)
- **AUTO:** 0 for the additive algorithms. For the multiplicative ones, the uniform value that reproduces the mean measured intensity, Σb/ΣL. R03 used 1, regardless of units.
- **MLOS:** the geometric mean over cameras of the back-projected b_i/L_i.

### F3. Built-in quality metrics (`RP_GroundTruthFile`, `RP_QualityPadding`, `RP_QualityLogFile`)
- The ground truth is resampled onto the reconstruction grid (trilinear, cell-centred).
- After every iteration, the CSV log gets:
  - Q = Σxg/√(Σx²Σg²) (Elsinga et al. 2006);
  - NRMSE = ‖x − g‖/‖g‖;
  - the NRMSE after the best scaling;
  - the reprojection error ‖b − Ax‖/‖b‖ for each camera.
- Without a ground truth, only the reprojection error is logged.

### F4. Diagnostics and outputs
- `RP_SaveEveryIteration 1` saves the volume after every iteration.
- `RP_SaveReprojections 1` writes `Reprojection_Camera_<c>_F<f>.pfm`.
- Timings and GPU memory are printed.

### F5. Validation modes (`RP_Mode`)
- `FORWARD` projects `RP_ForwardVolumeFile`, on its own grid, into every camera: a reference renderer for the tomography's own model.
- `ADJOINT_TEST` checks ⟨Ax, y⟩ = ⟨x, Aᵀy⟩ and Σ row sums = Σ column sums.

### F6. Other parameters
- `RP_StepFraction`: integration step as a fraction of the smallest voxel (default 0.5, as in R03 and R18).
- `RP_MARTVariant STANDARD|LINEARIZED`: the R03 "formulation 2" is kept for comparison.
- `RP_Positivity`: clip negative values for ART and SART (default on).
- `RP_PixelCenterOffset`: added to the pixel index for the DaVis models (default 0). **This is not verified against DaVis.** See VALIDATION.md D: a half-pixel error changes the volume by 6–9%.
- `RP_RayFitPlanes`; `RP_RandomSeed` for the RANDOM pixel order (R03 used an unseeded `default_random_engine`).
- `RP_NumberOfThreadsPerSide` and `RP_RaysTracedPerPixel` are accepted and ignored.

### F7. Per-camera gains (R04.1)
Real cameras differ in sensitivity (gain, exposure, filters, aperture). The solver fits `b = image / g_c`, where
`g_c = CP_ImageGain(c) × a_c`.

| Key | Meaning |
|---|---|
| `CP_ImageGain <cam> <g>` | user gain (default 1) |
| `RP_GainEstimation NONE` | `a_c = 1`: user gains only (default) |
| `RP_GainEstimation MAX` | `a_c` = each image's maximum, or `RP_GainPercentile` (over pixels whose ray crosses the box), as R01 did |
| `RP_GainEstimation REPROJECTION` | after each iteration, `a_c ← a_c · Σ b p / Σ p²` (least-squares slope of the image on its reprojection), alternating with the volume update. Starts from the previous frame's estimate. `RP_GainIterations n` limits it to iterations 1..n (0 = all but the last). |

- Only relative gains are observable, so the automatic factors are normalized to a geometric mean of 1. The final gains
  are printed in `CP_ImageGain` form, and logged per iteration as `gain_cam*` columns in the CSV.
- **Synthetic test** (helix, 4 cameras, camera 0 dimmed to 0.6×). Every method recovers the relative gain: user 0.600,
  MAX 0.598, percentile 99.9 0.595, REPROJECTION 0.600–0.603.
  - SART: dimming drops Q from 0.7934 to 0.7807, and all four corrections restore 0.7934.
  - SMART: Q does not change (0.8240 in every case). A uniform ratio on one camera gives a uniform multiplicative
    update to every voxel that camera sees, so it only rescales the volume. Gains matter for SMART where the error
    varies across the image, or where voxels are not seen by every camera, and always for ART/SART.
- **Real data** (2023.12.11.1 HSLIF jet, frame 25, SMART). REPROJECTION reduces camera 0's reprojection error from
  0.74 to 0.15; the others go from 0.15–0.23 to 0.10–0.14. The estimated gains (0.65, 1.32, 0.99, 1.19) agree within
  ±1.5% on frames 10, 25 and 45. MAX fails on those images: every image peaks near 255, so the maxima measure the
  brightest line of sight, not the sensitivity.
- **Recommended workflow:** estimate the gains once with REPROJECTION on a few bright frames, then fix them with
  `CP_ImageGain` and `RP_GainEstimation NONE`.

---

## 3. What did not change
- The parameter names, the camera keys (`CP_*`) and the RAYTRACE chief-ray model (pixel centre at index + 0.5; same rotation matrix as R18).
- The DaVis polynomial and pinhole forward formulas (`PolynomialWorldToCamera`, `PinholeWorldToCamera`) and the camera-model file format.
- The VTK format: legacy BINARY RECTILINEAR_GRID with an `EMISSION` field.

## 4. Files
| File | Purpose |
|---|---|
| `CUDA_Tomography_R04.cu`, `CudaTomography04.exe` | solver |
| `build.bat`, `build.sh` | build without the IDE |
| `Arguments.conf` | example configuration (all keys documented) |
| `tools/make_davis_calibration.py` | synthetic DaVis pinhole/polynomial files that reproduce R18 cameras |
| `validation/run_validation.py`, `validation/tomolib.py` | test suite (uses the R18 renderer and the `02/tools` Python modules) |
| `validation/VALIDATION.md`, `results.json`, `figures/` | evidence |
| `reference/` | R03 source and configuration files |
