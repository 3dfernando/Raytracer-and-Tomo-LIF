@echo off
REM Builds CUDA_Tomography_R04 without the Visual Studio IDE (needs nvcc and cl.exe on the PATH).
REM sm_86 = RTX 30xx; change -arch for other GPUs.
nvcc CUDA_Tomography_R04.cu -std=c++17 -O3 -arch=sm_86 -I. -Xcompiler "-openmp,-wd4996,-EHsc" -o CudaTomography04
