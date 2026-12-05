@echo off
REM Builds the Glowbox raytracer without the Visual Studio IDE.
REM Requires the CUDA toolkit (nvcc) and the MSVC command-line compiler (cl.exe) on the PATH.
REM sm_86 = RTX 30xx. Change -arch for other GPUs (e.g. sm_75, sm_89) or use -arch=native on CUDA >= 11.5.
nvcc CUDA_Raytracer_R18.cu -std=c++17 -O3 -arch=sm_86 -Xcompiler "-wd4996,-EHsc" -o CudaRaytracer18
