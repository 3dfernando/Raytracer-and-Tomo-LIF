# Glowbox Raytracer: changes from R17 to R18

**Base:** `01 - Original Glowbox Raytracing/CUDA_Raytracer_R17.cu` (a copy is in `reference/`)
**New:** `CUDA_Raytracer_R18.cu`
**Full line-by-line diff:** `CHANGES_R17_to_R18.diff` (`diff -u`, about 1970 lines)
**Evidence:** `validation/VALIDATION.md`. The test IDs (A–G) referenced below are the tests in that file.

The optics model didn't change. That covers the thin-lens ray generation, the rotation-matrix formula, the
half-voxel integration step, the Sharma RK4/Euler equations, and the cell-centred texture convention. R17's
renderer already used cell-centred voxels; R18 documents that convention and makes it explicit, so the tomography
code can adopt it.

R17 line numbers refer to `reference/CUDA_Raytracer_R17.cu`.

---

## 1. Correctness fixes

### C1. Per-image normalization replaced by absolute float output
- **R17** (l.1154–1163): `c_img.normalize(0,255)` stretched each camera's image to its own maximum, and the result was saved as an 8-bit BMP.
- **R18** (`main`, end of the frame loop):
  - Each image is saved as a **32-bit float PFM** (`<name>.pfm`). The pixel value is the mean emission line integral (emission × metres).
  - The BMP preview is kept, but every camera of a frame now shares **one** scale: `RP_PreviewScale`, or the frame maximum when set to 0.
  - The scale is written to `Render_F<n>_Summary.txt`, so the BMP can be converted back to intensity.
- **Why:** with per-image normalization, each camera had a different, unknown gain. A tomography solver would then try to match projections that can't all be satisfied at once, so the reconstruction would contain artefacts caused by the renderer. 8-bit quantization also limited accuracy to about 1/255.
- **Evidence:** test A. R18 matches the analytic chord to 2e-7. R17 errs by 6e-3 even after fitting a gain for it.

### C2. Box origin (`RP_BoxOrigin`) and box geometry from the VTK coordinates
- **R17** (l.762, 779–781, 800, 868, 890): the box was always centred at (0,0,0), and the VTK `X/Y/Z_COORDINATES` were skipped.
- **R18:**
  - `KernelParams.BoxMin/BoxMax` are used everywhere (`sampleVolume`, `intersectBox`, `exitDistance`).
  - The coordinates are read (`ReadVTK`). `ResolveBoxGeometry` takes the size and centre from the config when given, and from the coordinates otherwise.
  - Any disagreement larger than 0.01 voxel is printed as a warning.
- **Why:** the tomography code already supports `RP_BoxOrigin`. A synthetic test case is only meaningful if both programs place the volume in the same place. Silently ignoring the file's coordinates also hides errors where the config and the data don't match.
- **Evidence:** test A, offset rectangular box. R18 error is 2e-7; R17 error is 57% because the object is displaced.

### C3. Documented grid convention
- **R18 header:** voxel *i* is a cell centred at `O − L/2 + (i+0.5)·L/N`, and the box faces are the outer cell faces. This is CUDA's native texture convention, and the convention of the coordinates the tomography `SaveVTK` writes. `sampleVolume` implements it with unnormalized texel coordinates `u = (p − BoxMin)/d`.
- **Why:** you asked for one consistent convention. The tomography solver currently uses `i/(N−1)` (node-centred) internally, and it will need to change to this convention.
- **Evidence:** test B. The error converges at second order (×3.9 per doubling of resolution) and is 20× below the error a half-voxel misplacement would produce. Test C confirms the half-voxel shift in your ground-truth file (see below).

### C4. Exact chord integration (`intersectBox` + `integrateStraight`)
- **R17** (l.699–758, 872–934):
  - `intersectAABB` returned only the entry distance, and `0` meant "miss". Rays starting inside the box were discarded.
  - Axis-aligned rays divided by zero.
  - The integrator was a left Riemann sum that stopped at the first sample outside the box, dropping up to one step of path length per ray.
- **R18:**
  - The slab test returns `tNear` and `tFar` and handles zero direction components.
  - The chord `[max(tNear,0), tFar]` is split into an integer number of equal steps (≤ StepSize) and sampled at the step **midpoints**.
  - Positions are recomputed from the entry point each step, so round-off doesn't accumulate.
- **Why:** the lost partial step showed up as noise proportional to the emission at the exit face, and as a small bias.
- **Evidence:** test A. Uniform-box images equal the analytic chord length to float precision (max 1.9e-7).

### C5. Intensity averaged over rays
- **R17** (l.894, 938): the rays were summed, then hidden by the normalization.
- **R18** (`traceRays`): the sum is divided by `RaysTracedPerPixel`.
- **Why:** with absolute output (C1), the intensity must not depend on the sample count.

### C6. Random numbers: one independent Philox stream per pixel
- **R17** (l.765–769, 810, 1125–1126, 1140):
  - `initRng` and `traceRays` indexed `curandState` by `threadIdx` only, so the **same 64 states were shared and raced on by every block**.
  - The allocation was sized in bytes (`threadsPerBlock.x*…*numBlocks.y`) rather than in units of `sizeof(curandState)`.
- **R18** (`traceRays`): a local `curandStatePhilox4_32_10_t`, initialized with `curand_init(seed, subsequenceOffset + pixelId, 0)`. Philox initialization is cheap, needs no global state array, and gives each camera, IOR scale and frame its own stream (`RP_RandomSeed`). `initRng` and the state buffer were removed.
- **Why:** this was a data race with output that depends on how blocks happen to be scheduled.
- **Evidence:** test D.
  - R17 is **non-deterministic**: two identical runs differ in 2.4% of pixels, by up to 38/255.
  - R18 runs are bit-identical, and its noise level is the same as R17's (1.4%).
  - *Correction to my earlier review:* I predicted an 8×8-pixel periodic noise pattern. The autocorrelation test **didn't detect one**; lag-8 correlations are under 0.04 for both versions. The real effect of the bug is the non-determinism.

### C7. GPU memory leaks
- **R17** (l.1080–1081, 1173):
  - `cudaMalloc(&d_boxIOR,…)` and `cudaMalloc(&d_boxEmission,…)` overwrote the handles of the texture-bound 3D arrays, which were therefore never freed. `cudaFree` then released the wrong allocations. This leaked about 2 × volume size per frame (1 GB per frame at 512³).
  - `d_state` and `d_Integrator_Mode` were never freed (l.1125–1137).
- **R18:**
  - `UploadVolume`/`FreeVolume` own each `cudaArray` and texture object.
  - Small parameters are passed to the kernel by value (`KernelParams`), so there's nothing to free.
  - The IOR volume is only uploaded when an IOR scale is nonzero.
- **Evidence:** test F, batch of 3 frames. Free GPU memory is 5120.0 MB after every frame.

### C8. Robust VTK reader (`ReadVTK` rewritten)
- **R17** (l.189–418):
  - **Hung forever on emission-only files.** The second `SCALARS` search hit end-of-file, then the "read until space" loop (l.338–347) never ended. Tomography output and your ground-truth file are emission-only.
  - The IOR buffer was `malloc`ed but left uninitialized when not read, and was still uploaded.
  - `printf("%s", std::string)` (l.357) is undefined behaviour, and l.348 printed the wrong variable.
  - `totalBoxElements = xDim*yDim*zDim` was an `int` product that overflows above 1290³.
  - The reader searched for `SCALARS` byte by byte, through the binary data.
- **R18:**
  - The reader is section-based. It handles `DIMENSIONS`, `*_COORDINATES`, `POINT_DATA`, and any number of `SCALARS` sections in any order. EMISSION is required; IOR is read only when needed; unknown fields are skipped.
  - Data can be `float` or `double`, and is read in 1M-value blocks.
  - Element counts use 64-bit arithmetic, and every read is checked.
  - It fails clearly when EMISSION is missing, or when IOR is missing but needed.
- **Evidence:** test F (R17 was still hung after 60 s; R18 renders the file correctly to 1e-7). Test C renders your emission-only `00 - Ground Truth.vtk`.

### C9. Missing `RP_IORScale` no longer renders nothing
- **R17** (l.56–57, 1093): the list was a global with size 0 unless the line was present, so the render loop ran zero times and the program exited "successfully" with no images.
- **R18:** `RendererParameters::IOR_Scale_List` defaults to `{0}`.
- **Evidence:** test F (R17 wrote 0 images; R18 wrote an image).

### C10. Camera on the z axis
- **R17** (l.123): `denom = csp.x²+csp.y²` is 0, so the rotation matrix is NaN and the image is blank.
- **R18** (`InitializeCameraRotationMatrix`): identity when the camera looks down −z, or a 180° rotation about x when it looks up +z. It also aborts if the sensor position equals the target.
- **Evidence:** test F (the R17 image is all zeros; R18 error is 5e-7). Test E uses this camera.

### C11. Refraction integrator (`integrateRefracting`)
- **R17** (l.880–882, 894, 934):
  - `T` was initialized as `dir`, i.e. assuming n = 1 at the entry point.
  - Emission was weighted by `dt` instead of the arc length `ds = n·dt`.
  - The last step overshot the boundary.
  - Nothing capped the iteration count.
- **R18:**
  - `T = n(entry)·dir`, and the emission weight is `|T|·h`.
  - The final step is clipped to the boundary using `exitDistance`.
  - The iteration count is capped.
  - The integrator is selectable with `RP_RefractionIntegrator EULER|RK4`. EULER is the default, as in R17.
- **Why:** these follow Sharma et al.'s variables (dR/dt = T, |T| = n).
- **Evidence:** test E. The image position matches an independent ODE solution (scipy, tolerance 1e-12) within **0.002 px with RK4** and 0.007 px with Euler, for deflections of up to 2 px.

### C12. Frame-pattern matching
- **R17** (l.977–1006):
  - The regex was built by replacing `<frame>` with `\d+\` (relying on the trailing backslash to escape the next character).
  - Other regex characters in the file name weren't escaped.
  - Only lowercase `<frame>` was recognized.
  - A bare file name gave `directory_iterator("")`, which throws.
  - The frame order was arbitrary.
- **R18:**
  - The literal parts are escaped (`escapeRegex`), the frame number is captured by a regex group, and matching ignores case (the tomography code uses `<Frame>`).
  - An empty directory becomes `.`, and frames are sorted.
  - It aborts if nothing matches.
  - The unused `VTK_FileName` and `eraseSubStr` helpers were removed.
- **Evidence:** test F (`frame<Frame>.vtk` with frames 3, 7 and 12 renders the right values).

## 2. Toolchain and robustness

### T1. Texture objects instead of texture references
- **R17** (l.51–52, 783–802, 891, 1064–1076): uses `texture<float,3>` and `cudaBindTextureToArray`, which were deprecated in CUDA 11 and **removed in CUDA 12**.
- **R18:** `cudaTextureObject_t` (`UploadVolume`) with unnormalized coordinates and clamp addressing.
- **Why:** it builds on your CUDA 13.1 install as well as 11.8. I only tested 11.8, because your 13.1 install has no `nvcc` binary.

### T2. CUDA error checking (`CUDA_CHECK`)
- **R17:** no CUDA return value was checked, so failed allocations or killed kernels produced black or garbage images without any message.
- **R18:** every API call and kernel launch is checked, and failures abort with a message.

### T3. Tiled kernel launches (`RP_TileSize`, default 256)
- **R17** used one kernel per image. At 100 rays/pixel on 256³ that's about 8 s of GPU work in a single launch, well over the default 2 s Windows display watchdog (TDR) on a laptop GPU.
- **R18** launches 256×256-pixel tiles and synchronizes after each one.
- **Evidence:** test G (4 × 1024² cameras at 100 rays, 7.9 s per camera, no driver reset).

### T4. Config parser
- **R17** (l.150–161, 420–678):
  - `split(' ')` produced empty tokens for double spaces, kept `\r` from CRLF files in the last token, and accepted no comments or blank lines.
  - `printf(currentLine.substr(15).c_str())` (l.644) used a file path as a **format string**.
  - It returned `0` (success) on errors.
- **R18:**
  - Tokens split on any whitespace, and `\r` is stripped.
  - `//` comments (at the start of a line or after whitespace), `#` lines and blank lines are ignored.
  - Number-parsing errors are caught per line.
  - Camera parameters are table-driven; the parameter names and meanings are the same as R17.
  - Thread counts are validated (1–32 per side).
  - The program exits with `EXIT_FAILURE` on errors.
- **Evidence:** test F (a CRLF file with tabs, double spaces and comments renders correctly).

### T5. Config file on the command line
- **R18:** `CudaRaytracer18 [file.conf]`, defaulting to `Arguments.conf`.
- **Why:** lets the validation suite and scripts run several configs.

### T6. Kernel parameters passed by value
- **R17** `cudaMemcpy`'d `RendererParameters` to the device, which copied a `std::string` member byte by byte (not trivially copyable), plus a separate device `int` for the integrator mode.
- **R18:** a plain `KernelParams` struct and `CameraParameters` are passed directly as kernel arguments.

### T7. Smaller items
- Output and intermediate images are `float` instead of `double`.
- The uninitialized host image is no longer copied to the device.
- GPU time is measured with CUDA events per image; R17 printed a cumulative CPU clock.
- `%zu` is used for `size_t` values.
- The unused `<curand.h>` host API include was removed.
- `CameraParameters` became a named struct, which fixes MSVC warning C5208.

## 3. New features

| Parameter / output | Purpose |
|---|---|
| `RP_BoxOrigin x y z` | Box centre (C2). |
| `RP_OutputFileName` | Output pattern with `<Camera>`, `<Frame>` and `<IOR>` tokens, which may include a folder. The default `Render_Camera_<Camera>_F<Frame>` matches the tomography's `RP_CameraFileName`. `_IOR_x.xxxx` is appended automatically when several IOR scales would otherwise overwrite each other. |
| `RP_SaveFloatImages`, `RP_SavePreviewBMP`, `RP_PreviewScale` | Output control (C1). |
| `RP_RandomSeed` | Reproducible lens sampling (C6). |
| `RP_TextureFiltering SOFTWARE\|HARDWARE` | **SOFTWARE (default):** exact float trilinear from 8 point fetches, identical to the tomography's CPU interpolation. **HARDWARE:** texture-unit filtering with 9-bit weights. Both give the same accuracy on the test cases (test B) and the same speed (test G: 0.79 vs 0.78 s per camera). |
| `RP_RefractionIntegrator EULER\|RK4` | C11. |
| `RP_TileSize` | T3. |
| `Render_CameraGeometry.txt` | Exact camera parameters, rotation matrices, lens centres, focus distances and pinhole focal lengths in pixels, so the tomography RAYTRACE model can rebuild identical rays. |
| `Render_F<n>_Summary.txt` | Preview scale and the maximum of each image. |
| GPU free-memory print after each frame | Leak monitoring (C7). |

## 4. Finding about `00 - Ground Truth.vtk`

The phantom is exactly (rms residual 7e-8):

> E = 2 sin²(250 r) · exp(−(r/0.02)⁵) · [1 + cos(5θ + 250 z)]

It has 5 lobes and two radial rings (one period of sin² every π/250 = 12.6 mm, cut off at r ≈ 20 mm by the
super-Gaussian). The pattern twists at 50 rad/m, a helical pitch of 2π/50 = 0.126 m.

However, the field was evaluated at **x − d/2** (with d = 0.39 mm), while the file's coordinates say x. So the
object is displaced by half a voxel along +x, +y and +z relative to its own coordinates. Rendered against the
analytic field, the file gives errors of up to 9%. Against the field shifted by d/2, the error is 3e-4, the same
as a correctly sampled field (test C).

This is the same node-vs-cell mix-up the tomography code has, and it matters as soon as reconstructions are
compared with this ground truth. `tools/make_phantom.py helix` writes a correctly centred version.

## 5. Files added

| File | Purpose |
|---|---|
| `CUDA_Raytracer_R18.cu` | New renderer. |
| `build.bat`, `build.sh` | Command-line build (nvcc + MSVC `cl.exe`; no IDE). |
| `Arguments.conf` | Example config based on your R17 one, pointing at the ground truth and documenting the new options. Your original declares `Glowbox_CameraCount 1` with 10 cameras defined, so only camera 0 renders; I left that as it was. |
| `tools/vtkio.py`, `tools/glowbox.py` | VTK I/O, PFM reader, an independent numpy camera model, and analytic projections. |
| `tools/make_phantom.py` | Writes helix, Gaussian-blob and uniform phantoms on the cell-centred grid. |
| `tools/ground_truth_analysis/` | Scripts used to identify the ground-truth formula. |
| `validation/run_validation.py`, `validation/VALIDATION.md`, `validation/figures/` | Validation suite and its results. |
| `reference/` | Unmodified R17 source and config used as the base. |
