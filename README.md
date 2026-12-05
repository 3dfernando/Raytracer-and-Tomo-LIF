# Glowbox Raytracing & Tomography

## Project Description

Glowbox is a GPU-accelerated raytracing code using the CUDA library. A volumetric emission field is defined within a box (the "glowbox"), and arguments are passed through the Arguments.conf file to define the parameters of the raytracer as well as the camera points of view and optical properties. There are two modules for Glowbox: 

- Raytracer: This module is used to generate synthetic images. In the raytracer module, the glowbox emission field is provided by the user through a Paraview .vtk file. The Paraview file includes two fields of the same size: EMISSION is the emission field, and IOR is the field of index of refraction, which ideally is normalized to be between 0 and 1. The actual index of refraction is scaled through the Arguments.conf file, to allow for studies of the effect of the index of refraction on the images. Say, for example, we define 'RP_IORScale 0.01' in the Arguments.conf file. Then the actual index of refraction is n=1+IOR*RP_IORScale, varying between 1 and 1.01.

- Tomographic Reconstruction: This module is based on the raytracer module, and uses input images (not necessarily synthetic) along with the Arguments.conf file to define the camera positions and reconstruction parameters. A tomographic reconstruction algorithm is implemented in OpenMP (ART or MART). The algorithm then attempts to reconstructs the volumetric EMISSION field, saving is as a Reconstruction_#.vtk file once it is done. The implementation was done in OpenMP instead of CUDA because it turns out the order of the pixel update schedule changes the reconstruction. Three options are provided under the parameter RP_PixelOrder: BRIGHTNESS (from brightest to dimmest pixel), RASTER (simply goes through images line-by-line) and RANDOM (random schedule). Best results, especially for Tomo-LIF, were obtained with the BRIGHTNESS schedule.

## Citation

If you use any of this content in your project, please cite *F. Zigunov and J. Charonko, "Volumetric Reconstruction of LIF and PIV Light Fields under Variable Index of Refraction Media", 15th International Symposium on Particle Image Velocimetry (ISPIV) 2023*

## Usage

All codes are executables compiled in the \x64\Release folder for Win64 platforms. For the Glowbox_Raytracing codes, compile with NVCC (see compilation line as a comment at the top of each .cu file). The tomographic volumes will be saved as .vtk files (Paraview). A VTK viewer (vtk_viewer.html) is provided for quick visualization of the volumes. 

### Options Library

Both programs read a plain-text configuration file, `Arguments.conf` by default, or the file given as the first
command-line argument:

```
CudaRaytracer18 [config.conf]
CudaTomography04 [config.conf]
```

**File format**

- The first non-comment line must be `Glowbox_CameraCount N`, where N is the number of cameras (1 or more).
- Each later line is `KEY value(s)`, with fields separated by spaces or tabs. Keys are case-sensitive. Choice values
  (for example `SMART` or `rk4`) are not.
- Comments start with `//` or `#`, on their own line or after the values. Blank lines and Windows (CRLF) line endings
  are accepted.
- Unknown keys, or lines with too few values, are reported and ignored. The rest of the file is still read.
- Camera keys (`CP_*`) take the camera index (0-based) as their first value: `CP_KEY camera value(s)`.
- File-name values take the rest of the line, so paths may contain spaces. Name patterns accept the tokens `<Camera>`,
  `<Frame>` and, in the raytracer, `<IOR>`; the tokens are case-insensitive.
- Units are SI: lengths in metres.
- Format notation below: `int`, `float`, `0/1` (flag), `A|B|C` (one of the listed words), `path` (rest of the line).
  "1 or 3 values" means one value applied to x, y and z, or three values `x y z`.

#### Raytracer (`CudaRaytracer18`)

| Option | Format | Default | Description |
|---|---|---|---|
| `Glowbox_CameraCount` | `int` (first line) | required | Number of cameras; cameras 0 … N−1 are rendered. |
| `RP_BoxDataFile` | `path` | required | Input VTK volume, with fields `EMISSION` and (optionally) `IOR`. A `<Frame>` token renders every matching file, e.g. `Phantom_<Frame>.vtk`. |
| `RP_BoxSize` | `float`, 1 or 3 values | from the VTK coordinates | Box size [m]. |
| `RP_BoxOrigin` | `float`, 1 or 3 values | from the VTK coordinates | Box centre [m]. |
| `RP_IORScale` | `float` (one or more) | `0` | Refractive index n = 1 + IOR × scale. Several values render one image set per value (use `<IOR>` in the output name). 0 = straight rays. |
| `RP_RefractionIntegrator` | `EULER\|RK4` | `EULER` | Ray integrator used when `RP_IORScale` ≠ 0. |
| `RP_TextureFiltering` | `SOFTWARE\|HARDWARE` | `SOFTWARE` | `SOFTWARE`: exact trilinear interpolation (same as the tomography forward model). `HARDWARE`: GPU texture unit (9-bit weights). |
| `RP_RaysTracedPerPixel` | `int` ≥ 1 | `100` | Rays per pixel sampled over the lens aperture (depth of field). |
| `RP_RandomSeed` | `int` | `1337` | Seed of the lens sampling. |
| `RP_NumberOfThreadsPerSide` | `int` 1–32 | `8` | CUDA block size per side (threads per block = value²). |
| `RP_TileSize` | `int` ≥ 16 | `256` | Pixels per side of each kernel launch (keeps launches under the Windows watchdog limit). |
| `RP_OutputFileName` | `path` | `Render_Camera_<Camera>_F<Frame>` | Output name pattern without extension; `.pfm` and `.bmp` are appended. |
| `RP_SaveFloatImages` | `0/1` | `1` | Save 32-bit float PFM images (absolute intensity: mean emission line integral). |
| `RP_SavePreviewBMP` | `0/1` | `1` | Save 8-bit BMP previews, one common scale for all cameras of a frame. |
| `RP_PreviewScale` | `float` | `0` | Intensity mapped to 255 in the previews; 0 = maximum over all cameras of the frame. |

Camera options (`CP_KEY camera value(s)`):

| Option | Format | Default | Description |
|---|---|---|---|
| `CP_ImageWidthPixels` | `int` | `1024` | Image width [pixels]. |
| `CP_ImageHeightPixels` | `int` | `1024` | Image height [pixels]. |
| `CP_sensorWidth` | `float` | `0.015` | Sensor width [m]. |
| `CP_sensorHeight` | `float` | `0.015` | Sensor height [m]. |
| `CP_lensFocalLength` | `float` | `0.105` | Lens focal length [m]. |
| `CP_lensZlocation` | `float` | `0.115` | Distance from the lens to the sensor [m]. |
| `CP_lensFnumber` | `float` | `5.6` | Lens f-number (aperture diameter = focal length / f-number). |
| `CP_cameraSensorPosition` | `float float float` | `1.25 0.1 0.4` | Sensor position x y z [m]. |
| `CP_cameraTarget` | `float float float` | `0 0 0` | Point the camera looks at, x y z [m]. |

#### Tomography (`CudaTomography04`)

| Option | Format | Default | Description |
|---|---|---|---|
| `Glowbox_CameraCount` | `int` (first line) | required | Number of cameras. |
| `Glowbox_FrameCount` | `int` | `1` | Number of frames; frames 0 … N−1 are reconstructed. |
| `RP_Mode` | `RECONSTRUCT\|FORWARD\|ADJOINT_TEST` | `RECONSTRUCT` | `FORWARD` projects `RP_ForwardVolumeFile` into images; `ADJOINT_TEST` checks the projector against its transpose. |
| `RP_TomographyAlgorithm` | `ART\|SART\|MART\|SMART` | `SART` | Reconstruction algorithm. SART and SMART run on the GPU; ART and MART run sequentially on the CPU. |
| `RP_ReconstructionIterations` | `int` | `1` | Number of iterations. |
| `RP_GammaRelaxation` | `float` | `1.0` | Relaxation factor λ. |
| `RP_Subsets` | `CAMERA\|ALL` | `CAMERA` | SART/SMART: update after each camera (ordered subsets) or after all cameras. |
| `RP_PixelOrder` | `BRIGHTNESS\|RASTER\|RANDOM` | `RASTER` | ART/MART pixel update order. |
| `RP_RandomSeed` | `int` | `1337` | Seed of the `RANDOM` pixel order. |
| `RP_MARTVariant` | `STANDARD\|LINEARIZED` | `STANDARD` | MART update: `STANDARD` x ← x·(b/p)^(λa/a_max); `LINEARIZED` is the R03 formulation. |
| `RP_Initialization` | `AUTO\|UNIFORM\|MLOS` | `AUTO` | Initial volume. `AUTO`: 0 for ART/SART, Σb/ΣL for MART/SMART. `MLOS`: multiplicative line-of-sight. |
| `RP_InitialValue` | `float` | `0` | Value for `UNIFORM`; 0 = Σb/ΣL. |
| `RP_Positivity` | `0/1` | `1` | ART/SART: clip negative values. |
| `RP_Blur` | `float` | `0` | Gaussian smoothing between iterations, σ in voxels; 0 = off. |
| `RP_BlurLastIteration` | `0/1` | `0` | Also smooth after the last iteration. |
| `RP_BoxSize` | `float`, 1 or 3 values | `0.1` | Reconstruction box size [m]. |
| `RP_BoxOrigin` | `float`, 1 or 3 values | `0 0 0` | Box centre [m]. |
| `RP_BoxGridPoints` | `int`, 1 or 3 values | `128` | Voxels per axis (cell-centred grid). |
| `RP_StepFraction` | `float` | `0.5` | Ray integration step as a fraction of the smallest voxel size. |
| `RP_CameraModel` | `RAYTRACE` or `MODELFILE path` | `RAYTRACE` | `RAYTRACE`: cameras from the `CP_*` keys (same model as the raytracer). `MODELFILE`: DaVis pinhole or polynomial calibration file (format below). |
| `RP_PixelCenterOffset` | `float` | `0` | DaVis models: offset added to the integer pixel index. |
| `RP_RayFitPlanes` | `int` 2–64 | `5` | DaVis models: number of z planes used to build each pixel ray. |
| `RP_CameraFileName` | `path` | `Render_Camera_<Camera>_F<Frame>.pfm` | Input image pattern (`<Camera>`, `<Frame>` 0-based). `.pfm` is read as float; other formats (BMP, …) through CImg, channel 0. |
| `RP_ImageScale` | `float` | `1.0` | Multiplies the pixel values (0.00390625 reproduces R03's /256 for 8-bit images). |
| `RP_ImageThreshold` | `float` | `0` | Pixel values (after scaling) below this are set to 0. |
| `RP_GainEstimation` | `NONE\|MAX\|REPROJECTION` | `NONE` | Per-camera sensitivity. `NONE`: use `CP_ImageGain`. `MAX`: from each image's maximum (or percentile). `REPROJECTION`: fitted to the reprojection; prints `CP_ImageGain` lines to paste into the config. |
| `RP_GainPercentile` | `float` 1–100 | `100` | `MAX`: percentile of the pixels whose ray crosses the box. |
| `RP_GainIterations` | `int` ≥ 0 | `0` | `REPROJECTION`: re-estimate after iterations 1 … n; 0 = all but the last. |
| `RP_BoxOutputFile` | `path` | `Reconstruction_<Frame>.vtk` | Output VTK (field `EMISSION`, cell-centred coordinates). |
| `RP_SaveEveryIteration` | `0/1` | `0` | Save the volume after every iteration. |
| `RP_SaveReprojections` | `0/1` | `0` | Save `Reprojection_Camera_<c>_F<frame>.pfm` next to the output volume. |
| `RP_GroundTruthFile` | `path` | none | Optional reference volume: Q and NRMSE are computed every iteration. |
| `RP_QualityPadding` | `int` | `5` | Voxels discarded at each face for the quality metrics. |
| `RP_QualityLogFile` | `path` | `Reconstruction_Quality.csv` | CSV, one row per iteration: Q, NRMSE and per-camera reprojection error. |
| `RP_ForwardVolumeFile` | `path` | none | `FORWARD` mode: volume to project (on its own grid). |
| `RP_ForwardOutputFile` | `path` | `Forward_Camera_<Camera>.pfm` | `FORWARD` mode: output image pattern. |
| `RP_NumberOfThreadsPerSide`, `RP_RaysTracedPerPixel` | — | — | Accepted for compatibility with raytracer configs, and ignored. |

Camera options (`CP_KEY camera value(s)`): the same nine keys as the raytracer, used with `RP_CameraModel RAYTRACE`.
The tomography traces only the chief ray, so `CP_lensFnumber` and `CP_lensFocalLength` have no effect. One extra key:

| Option | Format | Default | Description |
|---|---|---|---|
| `CP_ImageGain` | `float` > 0 | `1.0` | Relative sensitivity: the camera's image is divided by this value. |

**Camera model file** (`RP_CameraModel MODELFILE path`), as written by `ConvertDavisXML_to_CalParamsFile.m`:

- **Line 1:** ignored (title).
- **Line 2:** `CameraModel Pinhole` or `CameraModel Polynomial`.
- **Line 3:** ignored (column header).
- **Then, for Pinhole:** one line per camera, `camera rx ry rz tx ty tz fx fy spx x0 y0 k1 k2 p1 p2` (16 values).
- **Then, for Polynomial:** one line per camera and calibration plane, `camera plane zPosition[mm] ox fx oy fy s0 t0 nx ny`,
  then the 10 `a` and the 10 `b` coefficients (31 values). Each camera needs at least two planes.
- **Camera numbering:** 1-based in this file, unlike the 0-based `CP_*` keys.

Examples: `reference/PinholeCalibration.conf` and `reference/PolynomialCalibration.conf` in `02 - Glowbox Tomography`.

## Authors and acknowledgment

This project is authored by Fernando Zigunov, under the advice of John Charonko (2023) at Los Alamos National Laboratory. 

## AI Generated Code

Note: This code was developed in 2023 but was updated in December 2026 with the assistance of Claude Code to eliminate many small bugs that persisted in the first publication. All results were verified against the original code and slight improvements in machine precision, reconstruction accuracy, and elimination of memory leaks were performed.
