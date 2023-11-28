# Glowbox Raytracing & Tomography

## Project Description

Glowbox is a GPU-accelerated raytracing code using the CUDA library. A volumetric emission field is defined within a box (the "glowbox"), and arguments are passed through the Arguments.conf file to define the parameters of the raytracer as well as the camera points of view and optical properties. There are two modules for Glowbox: 

- Raytracer: This module is used to generate synthetic images. In the raytracer module, the glowbox emission field is provided by the user through a Paraview .vtk file. The Paraview file includes two fields of the same size: EMISSION is the emission field, and IOR is the field of index of refraction, which ideally is normalized to be between 0 and 1. The actual index of refraction is scaled through the Arguments.conf file, to allow for studies of the effect of the index of refraction on the images. Say, for example, we define 'RP_IORScale 0.01' in the Arguments.conf file. Then the actual index of refraction is n=1+IOR*RP_IORScale, varying between 1 and 1.01.

- Raytracer "PIV": This is the same module as the "Raytracer" module, but it will create images from point-like particles instead. The particles are provided as a .vtk file (see Make_Particle_Field_Simple.m for an example of how the vtk file is structured). The PIV module also supports raytracing in variable IOR fields by changing RP_IORScale.

- Tomographic Reconstruction: This module is based on the raytracer module, and uses input images (not necessarily synthetic) along with the Arguments.conf file to define the camera positions and reconstruction parameters. A tomographic reconstruction algorithm is implemented in OpenMP (ART or MART). The algorithm then attempts to reconstructs the volumetric EMISSION field, saving is as a Reconstruction_#.vtk file once it is done. The implementation was done in OpenMP instead of CUDA because it turns out the order of the pixel update schedule changes the reconstruction. Three options are provided under the parameter RP_PixelOrder: BRIGHTNESS (from brightest to dimmest pixel), RASTER (simply goes through images line-by-line) and RANDOM (random schedule). Best results, especially for Tomo-LIF, were obtained with the BRIGHTNESS schedule.

## Usage

All codes are executables compiled in the \x64\Release folder for Win64 platforms. For the Glowbox_Raytracing codes, compile with NVCC (see compilation line as a comment at the top of each .cu file). The Glowbox_Tomography code was compiled in Visual Studio 2022. Yo

## Authors and acknowledgment

This project is authored by Fernando Zigunov, under the advice of John Charonko (2023) at Los Alamos National Laboratory. 

## License

The Glowbox project has not yet been released.
