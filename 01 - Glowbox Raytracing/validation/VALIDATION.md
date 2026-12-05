# R18 validation report

Reproduce with `python validation/run_validation.py` (about 6 min on an RTX 3060 Laptop GPU). Raw numbers are in
`results.json`, renders and logs in `runs/`, and figures in `figures/`.

## How the tests work

- **Independent reference.** Each reference is computed in numpy (`tools/glowbox.py`), using its own implementation of
  the camera, the box intersection and the line integral. Where a closed form exists it's used: the chord length for
  the uniform box, an erf-truncated Gaussian line integral for the blobs, and an ODE solution for refraction.
  Otherwise the reference is 1000-node Gauss–Legendre quadrature of the analytic field (the helix).
- **Pinhole cameras.** Unless stated otherwise, the cameras are pinholes (f/1e6, 1 ray/pixel), placed at 1.3225 m on
  4 different azimuths and elevations.
- **Error measure.** Errors are relative to the image maximum: `max|I − I_ref| / max I_ref` and `rms / max I_ref`.
  The table values are averaged (rms) or maximized (max) over the 4 cameras.
- **Comparing R17.** R17 outputs per-image-normalized 8-bit BMPs, so it is compared after fitting a least-squares
  gain. That is generous to R17: the gain partly absorbs systematic errors.

## A. Uniform box (exact answer: the chord length)

| Case | R18 rms | R18 max | R17 rms | R17 max |
|---|---|---|---|---|
| Cube 0.1 m centred at 0, 64³ | 3.8e-8 | 1.8e-7 | 1.7e-3 | 6.0e-3 |
| Box 0.08×0.06×0.05 m centred at (10, −5, 8) mm, 80×60×50 | 1.9e-8 | 1.9e-7 | 1.2e-1 | **5.7e-1** |

R18 is exact to float precision. R17 is limited by 8-bit quantization and the lost last step. It can't place an offset
box at all, because it has no origin parameter and ignores the VTK coordinates.
Figures: `A_cube_centred.png`, `A_rect_offset.png`.

## B. Gaussian blobs: convergence and grid convention

Three Gaussians (σ = 4, 3 and 2 mm) in a 0.1 m cube, at N = 64, 128 and 256.

| N | R18 HARDWARE rms / max | R18 SOFTWARE rms / max | R17 rms / max (gain-fitted) | Error a half-voxel shift would cause, rms / max |
|---|---|---|---|---|
| 64 | 1.50e-3 / 7.2e-2 | 1.50e-3 / 7.2e-2 | 1.12e-3 / 5.9e-2 | 8.4e-3 / 2.8e-1 |
| 128 | 3.87e-4 / 1.9e-2 | 3.87e-4 / 1.9e-2 | 4.34e-4 / 1.6e-2 | 4.2e-3 / 1.4e-1 |
| 256 | 9.78e-5 / 4.8e-3 | 9.78e-5 / 4.7e-3 | 4.19e-4 / 4.6e-3 | 2.1e-3 / 7.2e-2 |

- **Second-order convergence.** The R18 error falls by 3.9× per doubling of resolution, as expected for trilinear
  interpolation of a smooth field. At 64³ the σ = 2 mm blob is only 1.3 voxels wide, which explains the large max
  error there.
- **Grid convention confirmed.** At N = 256 the R18 error is 20× smaller than the error a half-voxel misplacement
  would cause. A wrong convention would therefore be obvious.
- **R17 stops improving at about 4e-4** because of 8-bit quantization. Its lower error at 64³ comes from the fitted gain.
- **Hardware and software filtering give the same result** here.

Figures: `B_convergence.png`, `B_blobs_N128.png`.

## C. Helix phantom (the analytic form of `00 - Ground Truth.vtk`)

Phantom: E = 2 sin²(250 r) exp(−(r/0.02)⁵) [1 + cos(5θ + 250 z)], 256³, box 0.1 m. Four 1024² cameras; every 4th
pixel is compared.

| Volume rendered by R18 | Reference | rms | max |
|---|---|---|---|
| Analytic field sampled at the cell centres | analytic | 3.3e-4 | 5.7e-3 |
| Your `00 - Ground Truth.vtk` (emission-only) | analytic | 5.5e-3 | **9.0e-2** |
| Your `00 - Ground Truth.vtk` | analytic field shifted by +d/2 in x, y, z | 3.3e-4 | 5.7e-3 |

The ground-truth file was sampled half a voxel off its own coordinates. Once that shift is accounted for, it renders
exactly like a correctly sampled field. Figure: `C_helix.png`.

## D. Lens-sampling noise (f/2.8, 4 rays vs a 1024-ray reference, 256² pixels)

| | R18 | R17 |
|---|---|---|
| Noise rms / max | 1.43e-2 | 1.50e-2 |
| Noise autocorrelation at lag 8 (x, y, xy) | 0.03, −0.01, −0.02 | 0.01, −0.01, 0.03 |
| Identical run repeated | **bit-identical** | **2.4% of pixels change (up to 38/255)** |

The shared R17 random states make its output non-deterministic. I did *not* detect the 8-pixel periodic pattern I had
predicted in the review. Figure: `D_noise.png`.

## E. Refraction (n = 1 + s·y/0.05; camera on the +z axis; blob at z = −30 mm; SOFTWARE filtering)

| s | Predicted row (ODE, tolerance 1e-12) | Euler error [px] | RK4 error [px] |
|---|---|---|---|
| 0 | 255.500 | −2e-7 | −2e-7 |
| 0.005 | 254.485 | +0.0055 | +0.0009 |
| 0.01 | 253.470 | +0.0074 | −0.0018 |

## F. Robustness and regressions

| Check | R18 | R17 |
|---|---|---|
| Emission-only VTK | renders (error 1.2e-7) | still running after 60 s (the infinite loop) |
| CRLF config with tabs, double spaces and comments | renders (error 1.2e-7) | not tested |
| No `RP_IORScale` line | image written | 0 images written |
| Camera exactly on the z axis | error 5e-7 | blank image (NaN rotation) |
| Batch `frame<Frame>.vtk`, frames 3, 7, 12 | values correct; free GPU memory 5120 / 5120 / 5120 MB | not tested (leak shown by the code, CHANGES.md C7) |

## G. Timing (helix 256³, four 1024² cameras, f/100)

| Run | Time per camera |
|---|---|
| R18, 10 rays, HARDWARE | 0.78 s |
| R18, 10 rays, SOFTWARE (default) | 0.79 s |
| R18, 100 rays (default), 256² tiles | 7.9 s, no watchdog reset |
| R17, 10 rays | about 1.2 s (CPU clock, includes host copy and save) |
