#!/bin/sh
# Same as build.bat, for Git Bash / Linux.
nvcc CUDA_Raytracer_R18.cu -std=c++17 -O3 -arch=sm_86 -Xcompiler "-wd4996,-EHsc" -o CudaRaytracer18
