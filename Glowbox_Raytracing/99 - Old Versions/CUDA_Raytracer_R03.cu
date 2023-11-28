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

#define PI 3.141592653589793

//****note: all units are assumed to be in meters****
#define BoxSize 0.1 //Size of the box where 3D data is contained within [m]
#define BoxDataDim 512 //Used when synthetic data is applied. This is the number of subdivisions in the box.
#define StepSize BoxSize/(2*BoxDataDim) //Step size for integrator

texture<float, 3> IORtexture;
cudaArray* d_boxData = NULL;

// ====================Structure Definitions================ 
typedef struct {
                int ImageWidthPixels = 1024; 
                int ImageHeightPixels = 1024;
                int NumberOfThreadsPerSide = 16;
                int RaysTracedPerPixel = 100;                
               } RendererParameters; // Structure to define the parameters of the renderer; initializes to default values

typedef struct {
                float sensorWidth = 0.015; //Sensor width [m] 
                float sensorHeight = 0.015; //Sensor height [m]
                float lensDiameter = 0.050; //Diameter of the lens aperture [m]    
                float lensZlocation = 0.115; //Distance from lens to camera sensor [m]
                float lensFocalLength = 0.105; //Focal length of the lens [m]
                //float cameraTarget[3] = {0, 0, 0};  //Position of the camera target (likely 0,0,0 as the box will be placed automatically centered at 0,0,0) 
                float3 cameraTarget = {0, 0, 0};  //Position of the camera target (likely 0,0,0 as the box will be placed automatically centered at 0,0,0) 
                //float cameraSensorPosition[3] = {1.25, 0.1, 0.4}; //Position of the camera sensor (looking at target)
                float3 cameraSensorPosition = {1.25, 0.1, 0.4}; //Position of the camera sensor (looking at target)
                float cameraRotationMatrix[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}}; //Initializes rotation matrix to identity
               } CameraParameters; // Structure to define the camera parameters; initializes to default values



// ====================Helper Functions================ 

__host__ __device__ float Norm(float3 V){
    //Computes the vector norm
    return sqrt(V.x*V.x+V.y*V.y+V.z*V.z);
}

__host__ __device__ float3 SubtractVectors(float3 A, float3 B){
    //Computes the vector subtraction A-B    
    return {A.x-B.x, A.y-B.y, A.z-B.z};
}

void InitializeCameraRotationMatrix(CameraParameters& CP){
    //This function computes, from the 3-element vectors CP.cameraTarget and CP.cameraSensorPosition, the camera rotation matrix.
    //Function populates the 3x3 rotation matrix inside the CameraParameters struct.
    //(see "Implementation of Rik's answer" at https://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d)
    //This is a C++ implementation of that code. Symbolic manipulation was used to come up with the equations below.
    //Note the specific implementation here rotates the Z axis [0;0;1] such that it points towards the camera view. That's because the lens ray tracing was done such that the z axis is the lens axis.

    float norm_csp;
    float3 deltaV, csp; //csp is the "b" vector in the Matlab code. It is a unit vector pointing from sensor to target.

    deltaV = SubtractVectors(CP.cameraTarget,CP.cameraSensorPosition);
    norm_csp = Norm(deltaV);    
    csp.x=(CP.cameraSensorPosition.x-CP.cameraTarget.x)/norm_csp; csp.y=(CP.cameraSensorPosition.y-CP.cameraTarget.y)/norm_csp; csp.z=(CP.cameraSensorPosition.z-CP.cameraTarget.z)/norm_csp; //Unit vector pointing from target to sensor

    // Populates rotation matrix
    float denom = csp.x*csp.x + csp.y*csp.y;

    CP.cameraRotationMatrix[0][0] = 1+(csp.x*csp.x*(csp.z-1))/denom; //[0][0]
    CP.cameraRotationMatrix[0][1] = (csp.x*csp.y*(csp.z-1))/denom; //[0][1]
    CP.cameraRotationMatrix[0][2] = csp.x; //[0][2]
    
    CP.cameraRotationMatrix[1][0] = CP.cameraRotationMatrix[0][1];
    CP.cameraRotationMatrix[1][1] = 1+(csp.y*csp.y*(csp.z-1))/denom;
    CP.cameraRotationMatrix[1][2] = csp.y;
    
    CP.cameraRotationMatrix[2][0] = -csp.x;
    CP.cameraRotationMatrix[2][1] = -csp.y;
    CP.cameraRotationMatrix[2][2] = csp.z;

    return;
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

__device__ bool isInsideBox(float3 Coords){
    //Determines if the coordinates x,y,z are inside the box
    return ((abs(Coords.x)<(BoxSize/2)) && (abs(Coords.y)<(BoxSize/2)) && (abs(Coords.z)<(BoxSize/2)));
}

__global__ void initRng(curandState *state, RendererParameters *RP) {
    int idx = (threadIdx.x * RP->NumberOfThreadsPerSide) + threadIdx.y;
    
    curand_init(1337, idx, 0, &state[idx]);
}

__global__ void traceRays(float *renderedImg, RendererParameters *RP, CameraParameters *CP, curandState *state) {
    int xPixel = blockIdx.x * blockDim.x + threadIdx.x;
    int yPixel = blockIdx.y * blockDim.y + threadIdx.y;
    int idxForRand = threadIdx.x * RP->NumberOfThreadsPerSide + threadIdx.y;

    //Defines where rays are coming from
    float rayx1 = (((float) xPixel/RP->ImageWidthPixels)-0.5) * CP->sensorWidth;
    float rayy1 = (((float) yPixel/RP->ImageHeightPixels)-0.5) * CP->sensorHeight;

    //Raytracing loop
    float IntensityCounter = 0.0f;
    float rLens, thetaLens; //For randomly sampling rays on lens
    float rayPhi1, rayTheta1; //Ray angles for transfer matrix, at the sensor
    float rayx2, rayPhi2, rayy2, rayTheta2; //Ray angles for transfer matrix, at the lens (sensor side)
    float rayx3, rayPhi3, rayy3, rayTheta3; //Ray angles for transfer matrix, at the lens (image side)
    
    float3 ray_rot, rayDir_rot;
    float intersectionDistance;    
    
    for (int ray = 0; ray<(RP->RaysTracedPerPixel); ray++){
        //Randomly samples rays
        rLens = sqrt(curand_uniform(&state[idxForRand])) * (CP->lensDiameter/2);        
        thetaLens = curand_uniform(&state[idxForRand]) * 2 * PI;

        rayx2 = cos(thetaLens) * rLens; //Ray positions at the lens
        rayy2 = sin(thetaLens) * rLens;
        rayPhi1 = (rayx2 - rayx1) / CP->lensZlocation; //Ray angles at the sensor
        rayTheta1 = (rayy2 - rayy1) / CP->lensZlocation;
        rayPhi2 = rayPhi1; rayTheta2 = rayTheta1; //Ray angles at the lens (sensor side)

        //Thin lens transfer matrix
        rayx3 = rayx2; //Ray positions at the lens
        rayy3 = rayy2; 
        rayPhi3 = rayPhi2 - rayx2/CP->lensFocalLength; //Ray angles at the lens (image side)
        rayTheta3 = rayTheta2 - rayy2/CP->lensFocalLength;
        
        //Now we know the ray angles in the camera axis reference frame, we need to translate to the world coordinate system.
        ray_rot.x = -(CP->cameraRotationMatrix[0][0]*rayx3 + CP->cameraRotationMatrix[0][1]*rayy3 + CP->cameraRotationMatrix[0][2]*CP->lensZlocation) + CP->cameraSensorPosition.x;
        ray_rot.y = -(CP->cameraRotationMatrix[1][0]*rayx3 + CP->cameraRotationMatrix[1][1]*rayy3 + CP->cameraRotationMatrix[1][2]*CP->lensZlocation) + CP->cameraSensorPosition.y;
        ray_rot.z = -(CP->cameraRotationMatrix[2][0]*rayx3 + CP->cameraRotationMatrix[2][1]*rayy3 + CP->cameraRotationMatrix[2][2]*CP->lensZlocation) + CP->cameraSensorPosition.z;
        
        rayDir_rot.x = -(CP->cameraRotationMatrix[0][0]*rayPhi3 + CP->cameraRotationMatrix[0][1]*rayTheta3 + CP->cameraRotationMatrix[0][2]);
        rayDir_rot.y = -(CP->cameraRotationMatrix[1][0]*rayPhi3 + CP->cameraRotationMatrix[1][1]*rayTheta3 + CP->cameraRotationMatrix[1][2]);
        rayDir_rot.z = -(CP->cameraRotationMatrix[2][0]*rayPhi3 + CP->cameraRotationMatrix[2][1]*rayTheta3 + CP->cameraRotationMatrix[2][2]);

        intersectionDistance = intersectAABB(ray_rot.x, ray_rot.y, ray_rot.z, rayDir_rot.x, rayDir_rot.y, rayDir_rot.z, -BoxSize/2, -BoxSize/2, -BoxSize/2, BoxSize/2, BoxSize/2, BoxSize/2);
               
        //If ray intersects, integrates through the volume
        if (intersectionDistance>0){
            //Normalizes the ray direction vector
            float DirLength = Norm(rayDir_rot);
            rayDir_rot.x = rayDir_rot.x/DirLength;
            rayDir_rot.y = rayDir_rot.y/DirLength;
            rayDir_rot.z = rayDir_rot.z/DirLength;

            //Gets the origin of the ray from the box intersection
            ray_rot.x = ray_rot.x + intersectionDistance*rayDir_rot.x;
            ray_rot.y = ray_rot.y + intersectionDistance*rayDir_rot.y;
            ray_rot.z = ray_rot.z + intersectionDistance*rayDir_rot.z;
            
            //Performs integration
            float ior_val;
            int IntegrationSteps = 0;
            do{
                ior_val = tex3D(IORtexture, ray_rot.x/BoxSize + 0.5, ray_rot.y/BoxSize + 0.5, ray_rot.z/BoxSize + 0.5);

                IntensityCounter+=ior_val;

                ray_rot.x=ray_rot.x+rayDir_rot.x*StepSize;
                ray_rot.y=ray_rot.y+rayDir_rot.y*StepSize;
                ray_rot.z=ray_rot.z+rayDir_rot.z*StepSize;

                IntegrationSteps++;
            }while(isInsideBox(ray_rot));
            
            
        }
    }

    renderedImg[(yPixel * RP->ImageWidthPixels) + xPixel] = IntensityCounter;
    return;
}





// ====================================================================================== 
// ====================================================================================== 
// ==================================Main Function======================================= 
// ====================================================================================== 
// ====================================================================================== 

int main() {   
    printf("Allocating CPU Memory...\n");
    //Configure Renderer
    RendererParameters RenderConfig; RendererParameters *d_RenderConfig;
    cudaMalloc(&d_RenderConfig, sizeof(RendererParameters));
    cudaMemcpy(d_RenderConfig, &RenderConfig, sizeof(RendererParameters), cudaMemcpyHostToDevice);
    
    //Configure Camera
    CameraParameters CameraConfig; CameraParameters *d_CameraConfig;
    InitializeCameraRotationMatrix(CameraConfig);
    cudaMalloc(&d_CameraConfig, sizeof(CameraParameters));
    cudaMemcpy(d_CameraConfig, &CameraConfig, sizeof(CameraParameters), cudaMemcpyHostToDevice);

   // Allocate CPU memory
   float *renderedImg;    float *d_renderedImg; 
   float *boxData;  
   int arraySize = sizeof(float) * RenderConfig.ImageWidthPixels * RenderConfig.ImageHeightPixels;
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
   cudaMemcpy(d_renderedImg, renderedImg, arraySize, cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    
    t = clock() - t0;
    double time_memory = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("Raytracer - Memory CPU to GPU: %f s\n",time_memory);

    //Presizes Kernel size
    dim3 threadsPerBlock(RenderConfig.NumberOfThreadsPerSide, RenderConfig.NumberOfThreadsPerSide);
    dim3 numBlocks(ceil(RenderConfig.ImageWidthPixels / (float) threadsPerBlock.x), ceil(RenderConfig.ImageHeightPixels / (float) threadsPerBlock.y));   

    curandState *d_state;
    cudaMalloc(&d_state, threadsPerBlock.x * threadsPerBlock.y * numBlocks.x * numBlocks.y); //Preallocates slightly more to ensure no memory leak happens.
    
    //Apply Raytracer Kernel
    initRng<<<numBlocks, threadsPerBlock>>>(d_state, d_RenderConfig); //initializes Random generator
    traceRays<<<numBlocks, threadsPerBlock>>>(d_renderedImg, d_RenderConfig, d_CameraConfig, d_state);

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
   cimg_library::CImg<float> c_img(RenderConfig.ImageWidthPixels,RenderConfig.ImageHeightPixels); 
   cimg_forXY(c_img,x,y) {c_img(x,y) = renderedImg[(y * RenderConfig.ImageWidthPixels) + x];}
   c_img.normalize(0,255);
   c_img.save("Render.bmp");

   //Frees memory
   free(renderedImg); free(boxData); cudaFree(d_renderedImg); cudaFree(d_boxData); cudaFree(d_RenderConfig); cudaFree(d_CameraConfig); 
    
    return 0;
}





