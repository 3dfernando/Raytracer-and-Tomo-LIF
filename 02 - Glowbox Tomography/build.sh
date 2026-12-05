#!/bin/sh
# Same as build.bat, for Git Bash.
nvcc CUDA_Tomography_R04.cu -std=c++17 -O3 -arch=sm_86 -I. -Xcompiler "-openmp,-wd4996,-EHsc" -o CudaTomography04
