#include <iostream>
#include <cstdlib>
#include <curand.h>
#include <curand_kernel.h>
#include <math.h>
#include <time.h>
#define cimg_display 0        // No need for X11 stuff
#include "CImg.h"

using namespace cimg_library;
using namespace std;

// ====================Constants for settings================
#define W   1024 //Width of the image to render, px
#define H   1024 //Height of the image to render, px
#define THREADS_DIM 16 //Number of threads in kernel (THREADS_DIM x THREADS_DIM)
#define PI 3.14159265359

#define RaysPerPixel 10000 //Number of rays traced for each pixel

//****note: all units are assumed to be in meters****
#define BoxSize 0.1 //Size of the box where 3D data is contained within [m]
#define BoxDataDim 512 //Used when synthetic data is applied. This is the number of subdivisions in the box.
#define StepSize BoxSize/(2*BoxDataDim) //Step size for integrator
float cameraTarget[] = {0, 0, 0}; //Position of the camera target (likely 0,0,0 as the box will be placed automatically centered at 0,0,0)
float cameraSensorPosition[] = {1.25, 0.1, 0.4}; //Position of the camera sensor (looking at target)

#define lensDiameter 0.05 //Diameter of the lens aperture [m]
#define lensZlocation 0.115  //Distance from lens to camera sensor [m]
#define lensFocalLength 0.105  //Focal length of the lens [m]

#define sensorSizeX 0.015 //Sensor width [m] 
#define sensorSizeY 0.015 //Sensor height [m]

texture<float, 3> IORtexture;
cudaArray* d_boxData = NULL;

// ====================Helper Functions================ 
float *FindCameraRotationMatrix(float Target[], float SensorPosition[]){
    //This function computes, from the 3-element vectors Target and SensorPosition, the camera rotation matrix.
    //Function returns pointer to 3x3 array with the rotation matrix.
    //(see "Implementation of Rik's answer" at https://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d)
    //This is a C++ implementation of that code. Symbolic manipulation was used to come up with the equations below.
    //Note the specific implementation here rotates the Z axis [0;0;1] such that it points towards the camera view. That's because the lens ray tracing was done such that the z axis is the lens axis.

    float* RotationMatrix = 0;
    float csp[3]; float norm_csp; //csp is the "b" vector in the Matlab code. It is a unit vector pointing from sensor to target.

    norm_csp = sqrt((Target[0]-SensorPosition[0])*(Target[0]-SensorPosition[0]) + (Target[1]-SensorPosition[1])*(Target[1]-SensorPosition[1]) + (Target[2]-SensorPosition[2])*(Target[2]-SensorPosition[2])); //Norm of the difference vector
    csp[0]=(SensorPosition[0]-Target[0])/norm_csp; csp[1]=(SensorPosition[1]-Target[1])/norm_csp; csp[2]=(SensorPosition[2]-Target[2])/norm_csp; //Unit vector pointing from target to sensor

    // Populates rotation matrix
    float denom = csp[0]*csp[0] + csp[1]*csp[1];

    RotationMatrix = new float[9];
    RotationMatrix[0] = 1+(csp[0]*csp[0]*(csp[2]-1))/denom; //[0][0]
    RotationMatrix[1] = (csp[0]*csp[1]*(csp[2]-1))/denom; //[0][1]
    RotationMatrix[2] = csp[0]; //[0][2]
    
    RotationMatrix[3] = RotationMatrix[1];
    RotationMatrix[4] = 1+(csp[1]*csp[1]*(csp[2]-1))/denom;
    RotationMatrix[5] = csp[1];
    
    RotationMatrix[6] = -csp[0];
    RotationMatrix[7] = -csp[1];
    RotationMatrix[8] = csp[2];

    return RotationMatrix;
}

// ====================GPU CUDA Function Kernels================

__device__ float intersectAABB(float originX, float originY, float originZ, float dirX, float dirY, float dirZ, float boxMinX, float boxMinY, float boxMinZ, float boxMaxX, float boxMaxY, float boxMaxZ) {
    //Returns the intersection between a ray and a bounding box; Smit's algorithm

    float tMin, tMax;   
    if (dirX>0){
        tMin = (boxMinX - originX) / dirX;
        tMax = (boxMaxX - originX) / dirX;
    } else {
        tMin = (boxMaxX - originX) / dirX;
        tMax = (boxMinX - originX) / dirX;
    }
 
    float tyMin, tyMax;
    if (dirY>0){
        tyMin = (boxMinY - originY) / dirY;
        tyMax = (boxMaxY - originY) / dirY;
    } else {
        tyMin = (boxMaxY - originY) / dirY;
        tyMax = (boxMinY - originY) / dirY;
    }

    if (tMin > tyMax){
        return 0;
    }
    if (tyMin > tMax){
        return 0;
    }

    if (tyMin > tMin){
        tMin = tyMin;
    }
    if (tyMax < tMax){
        tMax = tyMax;
    }

    float tzMin, tzMax;
    if (dirZ>0){
        tzMin = (boxMinZ - originZ) / dirZ;
        tzMax = (boxMaxZ - originZ) / dirZ;
    } else {
        tzMin = (boxMaxZ - originZ) / dirZ;
        tzMax = (boxMinZ - originZ) / dirZ;
    }

    if (tMin > tzMax){
        return 0;
    }
    if (tzMin > tMax){
        return 0;
    }

    if (tzMin > tMin){
        tMin = tzMin;
    }
    if (tzMax < tMax){
        tMax = tzMax;
    }

    return tMin;    
}

__device__ bool isInsideBox(float x, float y, float z){
    //Determines if the coordinates x,y,z are inside the box
    return ((abs(x)<(BoxSize/2)) && (abs(y)<(BoxSize/2)) && (abs(z)<(BoxSize/2)));
}

__global__ void initRng(curandState *state) {
    int idx = threadIdx.x * THREADS_DIM + threadIdx.y;
    curand_init(1337, idx, 0, &state[idx]);
}

__global__ void traceRays(float *renderedImg, float *RotationMatrix, float *camSensorPos, curandState *state) {
    int xPixel = blockIdx.x * blockDim.x + threadIdx.x;
    int yPixel = blockIdx.y * blockDim.y + threadIdx.y;
    int idxForRand = threadIdx.x * THREADS_DIM + threadIdx.y;

    //Defines where rays are coming from
    float rayx1 = (((float) xPixel/W)-0.5) * sensorSizeX;
    float rayy1 = (((float) yPixel/H)-0.5) * sensorSizeY;

    //Raytracing loop
    float IntensityCounter = 0.0f;
    float rLens, thetaLens; //For randomly sampling rays on lens
    float rayPhi1, rayTheta1; //Ray angles for transfer matrix, at the sensor
    float rayx2, rayPhi2, rayy2, rayTheta2; //Ray angles for transfer matrix, at the lens (sensor side)
    float rayx3, rayPhi3, rayy3, rayTheta3; //Ray angles for transfer matrix, at the lens (image side)
    
    float rayx_rot, rayy_rot, rayz_rot, rayPhi_rot, rayTheta_rot, rayPsi_rot;
    float intersectionDistance;

    
    for (int ray = 0; ray<RaysPerPixel; ray++){
        //Randomly samples rays
        rLens = sqrt(curand_uniform(&state[idxForRand])) * (lensDiameter/2);        
        thetaLens = curand_uniform(&state[idxForRand]) * 2 * PI;

        rayx2 = cos(thetaLens) * rLens; //Ray positions at the lens
        rayy2 = sin(thetaLens) * rLens;
        rayPhi1 = (rayx2 - rayx1) / lensZlocation; //Ray angles at the sensor
        rayTheta1 = (rayy2 - rayy1) / lensZlocation;
        rayPhi2 = rayPhi1; rayTheta2 = rayTheta1; //Ray angles at the lens (sensor side)

        //Thin lens transfer matrix
        rayx3 = rayx2; //Ray positions at the lens
        rayy3 = rayy2; 
        rayPhi3 = rayPhi2 - rayx2/lensFocalLength; //Ray angles at the lens (image side)
        rayTheta3 = rayTheta2 - rayy2/lensFocalLength;
        
        //Now we know the ray angles in the camera axis reference frame, we need to translate to the world coordinate system.
        rayx_rot = -(RotationMatrix[0]*rayx3 + RotationMatrix[1]*rayy3 + RotationMatrix[2]*lensZlocation) + camSensorPos[0];
        rayy_rot = -(RotationMatrix[3]*rayx3 + RotationMatrix[4]*rayy3 + RotationMatrix[5]*lensZlocation) + camSensorPos[1];
        rayz_rot = -(RotationMatrix[6]*rayx3 + RotationMatrix[7]*rayy3 + RotationMatrix[8]*lensZlocation) + camSensorPos[2];
        
        rayPhi_rot = -(RotationMatrix[0]*rayPhi3 + RotationMatrix[1]*rayTheta3 + RotationMatrix[2]);
        rayTheta_rot = -(RotationMatrix[3]*rayPhi3 + RotationMatrix[4]*rayTheta3 + RotationMatrix[5]);
        rayPsi_rot = -(RotationMatrix[6]*rayPhi3 + RotationMatrix[7]*rayTheta3 + RotationMatrix[8]);

        intersectionDistance = intersectAABB(rayx_rot, rayy_rot, rayz_rot, rayPhi_rot, rayTheta_rot, rayPsi_rot, -BoxSize/2, -BoxSize/2, -BoxSize/2, BoxSize/2, BoxSize/2, BoxSize/2);
               
        //If ray intersects, integrates through the volume
        if (intersectionDistance>0){
            //Normalizes the ray direction vector
            float DirLength = sqrt(rayPhi_rot*rayPhi_rot + rayTheta_rot*rayTheta_rot + rayPsi_rot*rayPsi_rot);
            rayPhi_rot = rayPhi_rot/DirLength;
            rayTheta_rot = rayTheta_rot/DirLength;
            rayPsi_rot = rayPsi_rot/DirLength;

            //Gets the origin of the ray from the box intersection
            rayx_rot = rayx_rot + intersectionDistance*rayPhi_rot;
            rayy_rot = rayy_rot + intersectionDistance*rayTheta_rot;
            rayz_rot = rayz_rot + intersectionDistance*rayPsi_rot;
            
            //Performs integration
            float ior_val;
            int IntegrationSteps = 0;
            do{
                ior_val = tex3D(IORtexture, rayx_rot/BoxSize + 0.5, rayy_rot/BoxSize + 0.5, rayz_rot/BoxSize + 0.5);

                IntensityCounter+=ior_val;

                rayx_rot=rayx_rot+rayPhi_rot*StepSize;
                rayy_rot=rayy_rot+rayTheta_rot*StepSize;
                rayz_rot=rayz_rot+rayPsi_rot*StepSize;

                IntegrationSteps++;
            }while(isInsideBox(rayx_rot, rayy_rot, rayz_rot));
            
            
        }
    }

    renderedImg[(yPixel * W) + xPixel] = IntensityCounter;
    return;
}







// ====================Main Function================ 
int main() {   
    printf("Start GPU Rendering...");
    //Gets camera rotation matrix
    float* RotationMatrix;    
    RotationMatrix = FindCameraRotationMatrix(cameraTarget, cameraSensorPosition);
    
   // Allocate CPU memory
   float *renderedImg;    float *d_renderedImg;  float *d_RotationMatrix; float *d_cameraSensorPosition;
   float *boxData;  
   int arraySize = sizeof(float) * W * H;
   renderedImg = (float*)malloc(arraySize);
   
   int boxArraySize = sizeof(float) * BoxDataDim * BoxDataDim * BoxDataDim;
   boxData = (float*)malloc(boxArraySize);

   //Fills box with a sphere
   float xLoc, yLoc, zLoc;
   float R;
   int idxBox;
   for (int xx=0; xx<BoxDataDim; xx++){ 
        xLoc = ((((float) xx)/BoxDataDim) - 0.5)*BoxSize;
        for (int yy=0; yy<BoxDataDim; yy++){
            yLoc = ((((float) yy)/BoxDataDim) - 0.5)*BoxSize;
            for (int zz=0; zz<BoxDataDim; zz++){
                zLoc = ((((float) zz)/BoxDataDim) - 0.5)*BoxSize;
                //R = sqrt(xLoc*xLoc + yLoc*yLoc + zLoc*zLoc); //Sphere
                R = sqrt(zLoc*zLoc + yLoc*yLoc); //Cylinder
                //R = max(abs(xLoc), max(abs(yLoc), abs(zLoc))); //Box
                idxBox = xx + yy*BoxDataDim + zz*BoxDataDim*BoxDataDim;
                if (R<0.02){
                    boxData[idxBox]=1.0f;
                }else{
                    boxData[idxBox]=0.0f;
                }
            }
        }
   }
   
    clock_t t0, t;
    t0 = clock();

    //Loads the 3D texture to memory
    cudaExtent extent;	extent.width = BoxDataDim;	extent.height = BoxDataDim; extent.depth = BoxDataDim;
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    cudaError status = cudaMalloc3DArray(&d_boxData,&desc,extent,cudaArrayDefault);

    cudaMemcpy3DParms copyParams = {0};
    copyParams.srcPtr = make_cudaPitchedPtr(boxData, extent.width*sizeof(float), extent.width, extent.height);
    copyParams.dstArray = d_boxData;
    copyParams.extent = extent;
    copyParams.kind = cudaMemcpyHostToDevice;
    cudaMemcpy3D(&copyParams);

    IORtexture.addressMode[0] = cudaAddressModeClamp;
    IORtexture.addressMode[1] = cudaAddressModeClamp; 
    IORtexture.addressMode[2] = cudaAddressModeClamp; 
    IORtexture.filterMode = cudaFilterModeLinear;
    IORtexture.normalized = true;
    cudaBindTextureToArray(IORtexture, d_boxData, desc);
    cudaDeviceSynchronize();

    t = clock() - t0;
    double time_3D = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("Raytracer - 3D Texture to GPU: %f s\n",time_3D);

   // Loads other variables to GPU Memory
   cudaMalloc(&d_renderedImg, arraySize);
   cudaMalloc(&d_boxData, boxArraySize);
   cudaMalloc(&d_cameraSensorPosition, sizeof(float)*3);
   cudaMalloc(&d_RotationMatrix, sizeof(float)*9);
   cudaMemcpy(d_renderedImg, renderedImg, arraySize, cudaMemcpyHostToDevice);
   cudaMemcpy(d_cameraSensorPosition, cameraSensorPosition, sizeof(float)*3, cudaMemcpyHostToDevice);
   cudaMemcpy(d_RotationMatrix, RotationMatrix, sizeof(float)*9, cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    
    t = clock() - t0;
    double time_memory = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("Raytracer - Memory CPU to GPU: %f s\n",time_memory);

    //Presizes Kernel size
    dim3 threadsPerBlock(THREADS_DIM, THREADS_DIM);
    dim3 numBlocks(ceil(W / (float) threadsPerBlock.x), ceil(H / (float) threadsPerBlock.y));   

    curandState *d_state;
    cudaMalloc(&d_state, threadsPerBlock.x * threadsPerBlock.y * numBlocks.x * numBlocks.y); //Preallocates slightly more to ensure no memory leak happens.
    
    //Apply Raytracer Kernel
    initRng<<<numBlocks, threadsPerBlock>>>(d_state); //initializes Random generator
    traceRays<<<numBlocks, threadsPerBlock>>>(d_renderedImg, d_RotationMatrix, d_cameraSensorPosition, d_state);

    cudaDeviceSynchronize();
    t = clock() - t0;
    double time_processing = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("Raytracer - Raytracing: %f s\n",time_processing);

    //Extracts array from GPU Memory
    cudaMemcpy(renderedImg, d_renderedImg, arraySize, cudaMemcpyDeviceToHost); 
    
    t = clock() - t0;
    double time_memory2 = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("Raytracer - Memory GPU to CPU: %f s\n",time_memory2);

    //Writes the image out as a bitmap
   cimg_library::CImg<float> c_img(W,H); 
   cimg_forXY(c_img,x,y) {c_img(x,y) = renderedImg[(y * W) + x]; }
   c_img.normalize(0,255);
   c_img.save("Render.bmp");

   //Frees memory
   free(renderedImg); free(boxData); cudaFree(d_renderedImg); cudaFree(d_cameraSensorPosition);  cudaFree(d_boxData); cudaFree(d_RotationMatrix); 
    
    return 0;
}





