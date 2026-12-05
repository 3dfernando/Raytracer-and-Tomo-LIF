//=========================================================
//=========================================================
//====================CUDA RAYTRACER=======================
//=========================================================
//=========================================================
//Developed by Fernando Zigunov and John Charonko (2023) - Extreme Fluids Group - Los Alamos National Laboratory
//R05 - Improved functions. Resolved bug with box intersection function (a lot of rays would be lost, image would be incorrect).
//R06 - Implemented RK4 integration for volumetric refraction
//R07, R08 - Implemented file reader for parsing camera inputs. Now multiple views can be rendered.
//R09 - Implemented RK4 and Euler integration; corrected problems; refraction now looks correct.
//R10 - Included RendererParameters in the file parser.

#include <iostream>
#include <fstream> 
#include <string>
#include <vector>
#include <iterator>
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

#define EmissionOnly 0 //Flag to indicate the TraceRays integrator to simulate only emission
#define EmissionAndRefractionRK4 1 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients
#define EmissionAndRefractionEuler 2 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients

#define MaxCameras 256 //Maximum number of cameras possible in the file (256 is already egregious!!)


//****note: all units are assumed to be in meters****
#define BoxDataDim 512 //Used when synthetic data is applied. This is the number of subdivisions in the box.

texture<float, 3> IORtexture;
texture<float, 3> EmissionTexture;
cudaArray* d_boxIOR = NULL;
cudaArray* d_boxEmission = NULL;

// ====================Structure Definitions================ 
typedef struct {
                int NumberOfThreadsPerSide = 8;
                int RaysTracedPerPixel = 100; 
                double BoxSize = 0.1; //Size of the box where 3D data is contained within [m]
                double StepSize; //Step size for integrator
                double GridDelta; //Delta value for derivative approximation
               } RendererParameters; // Structure to define the parameters of the renderer; initializes to default values

typedef struct {
                int ImageWidthPixels = 1024; 
                int ImageHeightPixels = 1024;
                double sensorWidth = 0.015; //Sensor width [m] 
                double sensorHeight = 0.015; //Sensor height [m]
                double lensFnumber = 5.6; //F-Number of the lens aperture (f# =f/D)   
                double lensZlocation = 0.115; //Distance from lens to camera sensor [m]
                double lensFocalLength = 0.105; //Focal length of the lens [m]
                double3 cameraTarget = {0, 0, 0};  //Position of the camera target (likely 0,0,0 as the box will be placed automatically centered at 0,0,0) 
                double3 cameraSensorPosition = {1.25, 0.1, 0.4}; //Position of the camera sensor (looking at target) {1.1, 0.5, -0.55}
                double cameraRotationMatrix[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}}; //Initializes rotation matrix to identity
               } CameraParameters; // Structure to define the camera parameters; initializes to default values



// ====================Helper Functions================ 
#pragma region

__host__ __device__ double Norm(double3 V){
    //Computes the vector norm
    return sqrt(V.x*V.x+V.y*V.y+V.z*V.z);
}

__host__ __device__ double3 SubtractVectors(double3 A, double3 B){
    //Computes the vector subtraction A-B    
    return {A.x-B.x, A.y-B.y, A.z-B.z};
}

void InitializeCameraRotationMatrix(CameraParameters& CP){
    //This function computes, from the 3-element vectors CP.cameraTarget and CP.cameraSensorPosition, the camera rotation matrix.
    //Function populates the 3x3 rotation matrix inside the CameraParameters struct.
    //(see "Implementation of Rik's answer" at https://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d)
    //This is a C++ implementation of that code. Symbolic manipulation was used to come up with the equations below.
    //Note the specific implementation here rotates the Z axis [0;0;1] such that it points towards the camera view. That's because the lens ray tracing was done such that the z axis is the lens axis.

    double norm_csp;
    double3 deltaV, csp; //csp is the "b" vector in the Matlab code. It is a unit vector pointing from sensor to target.

    deltaV = SubtractVectors(CP.cameraTarget,CP.cameraSensorPosition);
    norm_csp = Norm(deltaV);    
    csp.x=(CP.cameraSensorPosition.x-CP.cameraTarget.x)/norm_csp; csp.y=(CP.cameraSensorPosition.y-CP.cameraTarget.y)/norm_csp; csp.z=(CP.cameraSensorPosition.z-CP.cameraTarget.z)/norm_csp; //Unit vector pointing from target to sensor

    // Populates rotation matrix
    double denom = csp.x*csp.x + csp.y*csp.y;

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

vector<string> split(const string &text, char sep) {
    //little helper function to split strings
    //https://stackoverflow.com/a/7408245/20827864
    vector<string> tokens;
    size_t start = 0, end = 0;
    while ((end = text.find(sep, start)) != string::npos) {
        tokens.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    tokens.push_back(text.substr(start));
    return tokens;
}

bool IsCameraIndexWithinRange(int SelectedCamera, vector<CameraParameters>& CPvec, int lineNumber){
    //Auxiliary function to determine if input text file is correct
    if(SelectedCamera < 0) {
        printf("Error in line #%d: Camera index cannot be less than zero. Ignoring line. \n", lineNumber);
        return false;
    }else if(SelectedCamera >= CPvec.size()){
        printf("Error in line #%d: Camera index cannot be greater than the number of cameras (%d). Ignoring line. \n", lineNumber, CPvec.size());
        return false;
    }else{
        //Parameter is within range; 
        return true;
    }
}

bool ParseInputParameterFile(string fileName, vector<CameraParameters>& CPvec, RendererParameters& RP){
    //This function reads the input parameter file, which initializes the renderer parameters as well as the camera parameters.
    //Input file has the following format:
    //PPPPPP XX YYYYY
    //where PPPPPP is the parameter name, XX is the camera referenced (start at 0) and YYYYY is the parameter value. A line break character separates the parameters. No other characters are allowed after XXXX.
    //The first line of the input file must contain: Glowbox_CameraCount YY, where YY is the number of cameras to be defined.
    //

    ifstream fileRead(fileName, ifstream::in);
    if (!fileRead) {
        printf("Unable to open file");
        return false;
    }
    string currentLine;
    int lineNumber = 0;
    while (getline(fileRead, currentLine))
    {
        //Goes through the file, line by line.
        vector<string> words = split(currentLine, ' '); //Splits string into its "words"

        printf("===line #%d: ", lineNumber); //Prints out line for debugging purposes
        cout << currentLine << "===" << endl; //Prints out line for debugging purposes

        if (lineNumber == 0){
            //First line must define the number of cameras.
            if (words[0].compare("Glowbox_CameraCount") == 0){
                printf("Glowbox file format identified. \n");                
                if (words.size() >= 2){
                    //Tries to parse the first argument for the number of cameras.
                    int CamCount;
                    CamCount = stoi(words[1]);
                    if (CamCount <= 0) {
                        //Invalid number 
                        printf("File header specified %d cameras, which is just not possible. Aborting. \n", CamCount);
                        return false; //Incorrect file header; send error to abort
                    }else if (CamCount > MaxCameras){
                        //Too many cameras
                        printf("File header specifies more than %d cameras. Aborting. \n", MaxCameras);
                        return false; //Incorrect file header; send error to abort
                    }else{
                        //Allocates cameras in the camera vector (not most efficient but who cares for a handful of cameras)
                        printf("Integer number of cameras: %d. \n", CamCount);
                        for (int i = 0; i < CamCount; ++i)
                        {
                            CameraParameters CP1;
                            CPvec.push_back(CP1);
                        }
                    }
                }else{
                    //Header did not specify number of cameras.
                    printf("Incorrect file header - Number of cameras not specified. First line must be 'Glowbox_CameraCount YY' (YY = number of cameras). \n");
                    return false; //Incorrect file header; send error to abort
                }

            } else {
                printf("Incorrect file header. First line must be 'Glowbox_CameraCount YY' (YY = number of cameras). \n");
                return false; //Incorrect file header; send error to abort
            }
        }else{
            //All other lines contain a parameter. Parses parameters here.
            int SelectedCamera = 0;
            if (words[0].compare("CP_ImageWidthPixels") == 0){
                printf("Parameter 'CP_ImageWidthPixels' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    int WidthPx = stoi(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].ImageWidthPixels = WidthPx;
                        printf("Cameras[%d].ImageWidthPixels = %d.\n", SelectedCamera, WidthPx);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_ImageHeightPixels") == 0){
                printf("Parameter 'CP_ImageHeightPixels' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    int HeightPx = stoi(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].ImageHeightPixels = HeightPx;
                        printf("Cameras[%d].ImageHeightPixels = %d.\n", SelectedCamera, HeightPx);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_sensorWidth") == 0){
                printf("Parameter 'CP_sensorWidth' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    double Width = stod(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].sensorWidth = Width;
                        printf("Cameras[%d].sensorWidth = %f.\n", SelectedCamera, Width);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_sensorHeight") == 0){
                printf("Parameter 'CP_sensorHeight' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    double Height = stod(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].sensorHeight = Height;
                        printf("Cameras[%d].sensorHeight = %f.\n", SelectedCamera, Height);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_lensFnumber") == 0){
                printf("Parameter 'CP_lensFnumber' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    double lensFno = stod(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].lensFnumber = lensFno;
                        printf("Cameras[%d].lensFnumber = %f.\n", SelectedCamera, lensFno);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_lensZlocation") == 0){
                printf("Parameter 'CP_lensZlocation' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    double lensZ = stod(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].lensZlocation = lensZ;
                        printf("Cameras[%d].lensZlocation = %f.\n", SelectedCamera, lensZ);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_lensFocalLength") == 0){
                printf("Parameter 'CP_lensFocalLength' identified. \n");
                if (words.size()>=3){
                    SelectedCamera = stoi(words[1]);
                    double lensF = stod(words[2]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].lensFocalLength = lensF;
                        printf("Cameras[%d].lensFocalLength = %f.\n", SelectedCamera, lensF);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (2 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_cameraTarget") == 0){
                printf("Parameter 'CP_cameraTarget' identified. \n");
                if (words.size()>=5){
                    SelectedCamera = stoi(words[1]);
                    double3 camTarg;
                    camTarg.x = stod(words[2]);
                    camTarg.y = stod(words[3]);
                    camTarg.z = stod(words[4]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].cameraTarget = camTarg;
                        printf("Cameras[%d].cameraTarget = [%f %f %f].\n", SelectedCamera, camTarg.x, camTarg.y, camTarg.z);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (4 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("CP_cameraSensorPosition") == 0){
                printf("Parameter 'CP_cameraSensorPosition' identified. \n");
                if (words.size()>=5){
                    SelectedCamera = stoi(words[1]);
                    double3 camSensPos;
                    camSensPos.x = stod(words[2]);
                    camSensPos.y = stod(words[3]);
                    camSensPos.z = stod(words[4]);
                    bool idxOK = IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber);           
                    if (idxOK){
                        //Only attempts to access camera vector if index is valid 
                        CPvec[SelectedCamera].cameraSensorPosition = camSensPos;
                        printf("Cameras[%d].cameraSensorPosition = [%f %f %f].\n", SelectedCamera, camSensPos.x, camSensPos.y, camSensPos.z);
                    }   
                }else{
                    printf("Error in line #%d: Not enough arguments (4 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_NumberOfThreadsPerSide") == 0){
                printf("Parameter 'RP_NumberOfThreadsPerSide' identified. \n");
                if (words.size()>=2){
                    RP.NumberOfThreadsPerSide = stoi(words[1]);
                    printf("RendererParameters.NumberOfThreadsPerSide = %d.\n", RP.NumberOfThreadsPerSide);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_RaysTracedPerPixel") == 0){
                printf("Parameter 'RP_RaysTracedPerPixel' identified. \n");
                if (words.size()>=2){
                    RP.RaysTracedPerPixel = stoi(words[1]);
                    printf("RendererParameters.RaysTracedPerPixel = %d.\n", RP.RaysTracedPerPixel);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxSize") == 0){
                printf("Parameter 'RP_BoxSize' identified. \n");
                if (words.size()>=2){
                    RP.BoxSize = stod(words[1]);
                    printf("RendererParameters.BoxSize = %d.\n", RP.BoxSize);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else{
                //Parameter not programmed
                printf("This parameter was not recognized. Ignoring line #%d. \n", lineNumber);
                //printf("Parameter: %s\n", words[0].c_str());
            }
        }

        lineNumber++;
    }

    return true;
} 
#pragma endregion

// ====================GPU CUDA Function Kernels================
#pragma region  
__device__ double intersectAABB(double3 origin, double3 dir, double3 boxMin, double3 boxMax) {
    //Returns the intersection between a ray and a bounding box; Smit's algorithm

    double tMin, tMax;   
    if (dir.x>0){
        tMin = (boxMin.x - origin.x) / dir.x;
        tMax = (boxMax.x - origin.x) / dir.x;
    } else {
        tMin = (boxMax.x - origin.x) / dir.x;
        tMax = (boxMin.x - origin.x) / dir.x;
    }
 
    double tyMin, tyMax;
    if (dir.y>0){
        tyMin = (boxMin.y - origin.y) / dir.y;
        tyMax = (boxMax.y - origin.y) / dir.y;
    } else {
        tyMin = (boxMax.y - origin.y) / dir.y;
        tyMax = (boxMin.y - origin.y) / dir.y;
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

    double tzMin, tzMax;
    if (dir.z>0){
        tzMin = (boxMin.z - origin.z) / dir.z;
        tzMax = (boxMax.z - origin.z) / dir.z;
    } else {
        tzMin = (boxMax.z - origin.z) / dir.z;
        tzMax = (boxMin.z - origin.z) / dir.z;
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

__device__ bool isInsideBox(float3 Coords, RendererParameters *RP){
    //Determines if the coordinates x,y,z are inside the box
    return ((abs(Coords.x)<(RP->BoxSize/2)) && (abs(Coords.y)<(RP->BoxSize/2)) && (abs(Coords.z)<(RP->BoxSize/2)));
}

__global__ void initRng(curandState *state, RendererParameters *RP) {
    int idx = (threadIdx.x * RP->NumberOfThreadsPerSide) + threadIdx.y;
    
    curand_init(1337, idx, 0, &state[idx]);
}

__device__ float3 compute_Dfn_nGradn(float3 Coords, RendererParameters *RP){
    // This function will compute the D function in Sharma's paper. (i.e., n*grad(n))
    float3 normalizedCoord_Center;
    float3 normalizedCoord_Up;
    float3 normalizedCoord_Dn;
    float ior_val;
    float3 ior_grad, Dfn;

    normalizedCoord_Center.x = Coords.x/RP->BoxSize + 0.5f; normalizedCoord_Center.y = Coords.y/RP->BoxSize + 0.5f; normalizedCoord_Center.z = Coords.z/RP->BoxSize + 0.5f;
    normalizedCoord_Up.x = (Coords.x+RP->GridDelta)/RP->BoxSize + 0.5f; normalizedCoord_Up.y = (Coords.y+RP->GridDelta)/RP->BoxSize + 0.5f; normalizedCoord_Up.z = (Coords.z+RP->GridDelta)/RP->BoxSize + 0.5f;
    normalizedCoord_Dn.x = (Coords.x-RP->GridDelta)/RP->BoxSize + 0.5f; normalizedCoord_Dn.y = (Coords.y-RP->GridDelta)/RP->BoxSize + 0.5f; normalizedCoord_Dn.z = (Coords.z-RP->GridDelta)/RP->BoxSize + 0.5f;

    ior_val = tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Center.z);
    ior_grad.x = (tex3D(IORtexture, normalizedCoord_Up.x, normalizedCoord_Center.y, normalizedCoord_Center.z) - tex3D(IORtexture, normalizedCoord_Dn.x, normalizedCoord_Center.y, normalizedCoord_Center.z)) / (2*RP->GridDelta);
    ior_grad.y = (tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Up.y, normalizedCoord_Center.z) - tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Dn.y, normalizedCoord_Center.z)) / (2*RP->GridDelta);
    ior_grad.z = (tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Up.z) - tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Dn.z)) / (2*RP->GridDelta);
    
    Dfn.x = ior_val * ior_grad.x;
    Dfn.y = ior_val * ior_grad.y;
    Dfn.z = ior_val * ior_grad.z;

    return Dfn;    
}

__global__ void traceRays(double *renderedImg, RendererParameters *RP, CameraParameters *CP, curandState *state, int *IntegratorMode) {
    int xPixel = blockIdx.x * blockDim.x + threadIdx.x;
    int yPixel = blockIdx.y * blockDim.y + threadIdx.y;
    int idxForRand = threadIdx.x * RP->NumberOfThreadsPerSide + threadIdx.y;

    //Defines where rays are coming from
    double rayx1 = ((((double) xPixel+0.5)/(CP->ImageWidthPixels))-0.5) * (CP->sensorWidth); //Adds 0.5 to the pixel (x,y) indices to consider the physical center of the pixel
    double rayy1 = ((((double) yPixel+0.5)/(CP->ImageHeightPixels))-0.5) * (CP->sensorHeight);

    //Raytracing loop
    double IntensityIntegrator = 0.0f;
    double rLens, thetaLens; //For randomly sampling rays on lens
    double rayPhi1, rayTheta1; //Ray angles for transfer matrix, at the sensor
    double rayx2, rayPhi2, rayy2, rayTheta2; //Ray angles for transfer matrix, at the lens (sensor side)
    double rayx3, rayPhi3, rayy3, rayTheta3; //Ray angles for transfer matrix, at the lens (image side)
    
    double3 ray_rot, rayDir_rot;
    double intersectionDistance;    
    
    for (int ray = 0; ray<(RP->RaysTracedPerPixel); ray++){
        //Randomly samples rays
        double lensDiameter = CP->lensFocalLength / CP->lensFnumber;
        rLens = sqrt(curand_uniform(&state[idxForRand])) * (lensDiameter/2);        
        thetaLens = curand_uniform(&state[idxForRand]) * 2 * PI;    

        rayx2 = cos(thetaLens) * rLens; //Ray positions at the lens
        rayy2 = sin(thetaLens) * rLens;
        rayPhi1 = (rayx2 - rayx1) / (CP->lensZlocation); //Ray angles at the sensor
        rayTheta1 = (rayy2 - rayy1) / (CP->lensZlocation);
        rayPhi2 = rayPhi1; rayTheta2 = rayTheta1; //Ray angles at the lens (sensor side)        

        //Thin lens transfer matrix
        rayx3 = rayx2; //Ray positions at the lens
        rayy3 = rayy2; 
        rayPhi3 = rayPhi2 - rayx2/(CP->lensFocalLength); //Ray angles at the lens (image side)
        rayTheta3 = rayTheta2 - rayy2/(CP->lensFocalLength);        
        
        //Now we know the ray angles in the camera axis reference frame, we need to translate to the world coordinate system.
        ray_rot.x = -(CP->cameraRotationMatrix[0][0]*rayx3 + CP->cameraRotationMatrix[0][1]*rayy3 + CP->cameraRotationMatrix[0][2]*CP->lensZlocation) + CP->cameraSensorPosition.x;
        ray_rot.y = -(CP->cameraRotationMatrix[1][0]*rayx3 + CP->cameraRotationMatrix[1][1]*rayy3 + CP->cameraRotationMatrix[1][2]*CP->lensZlocation) + CP->cameraSensorPosition.y;
        ray_rot.z = -(CP->cameraRotationMatrix[2][0]*rayx3 + CP->cameraRotationMatrix[2][1]*rayy3 + CP->cameraRotationMatrix[2][2]*CP->lensZlocation) + CP->cameraSensorPosition.z;
        
        rayDir_rot.x = -(CP->cameraRotationMatrix[0][0]*rayPhi3 + CP->cameraRotationMatrix[0][1]*rayTheta3 + CP->cameraRotationMatrix[0][2]);
        rayDir_rot.y = -(CP->cameraRotationMatrix[1][0]*rayPhi3 + CP->cameraRotationMatrix[1][1]*rayTheta3 + CP->cameraRotationMatrix[1][2]);
        rayDir_rot.z = -(CP->cameraRotationMatrix[2][0]*rayPhi3 + CP->cameraRotationMatrix[2][1]*rayTheta3 + CP->cameraRotationMatrix[2][2]);
        
        //Normalizes the ray direction vector
        double DirLength = Norm(rayDir_rot);
        rayDir_rot.x = rayDir_rot.x/DirLength;
        rayDir_rot.y = rayDir_rot.y/DirLength;
        rayDir_rot.z = rayDir_rot.z/DirLength;
                
        double3 BoxMin = {-RP->BoxSize/2, -RP->BoxSize/2, -RP->BoxSize/2}; double3 BoxMax = {RP->BoxSize/2, RP->BoxSize/2, RP->BoxSize/2};
        intersectionDistance = intersectAABB(ray_rot, rayDir_rot, BoxMin, BoxMax);
        
        //If ray intersects, integrates through the volume
        if (intersectionDistance > 0){
            float3 rayPosition_R, rayDirection_T;
            //Gets the origin of the ray from the box intersection.
            //Initializes the RK-4 integrator
            rayPosition_R.x = ray_rot.x + intersectionDistance*rayDir_rot.x;
            rayPosition_R.y = ray_rot.y + intersectionDistance*rayDir_rot.y;
            rayPosition_R.z = ray_rot.z + intersectionDistance*rayDir_rot.z;

            rayDirection_T.x = rayDir_rot.x; //Assumes IOR ouside box is 1, so T_x=n*cos(alpha) is just T_x=cos(alpha)
            rayDirection_T.y = rayDir_rot.y;
            rayDirection_T.z = rayDir_rot.z;

            //Performs integration through the box domain
            float3 normalizedCenterCoord;
            float emission_val;
            float3 A, B, C, D;
            float3 tempD, tempR;
            do{
                normalizedCenterCoord = {(float) (rayPosition_R.x/RP->BoxSize + 0.5), (float) (rayPosition_R.y/RP->BoxSize + 0.5), (float) (rayPosition_R.z/RP->BoxSize + 0.5)};
                emission_val = tex3D(EmissionTexture, normalizedCenterCoord.x, normalizedCenterCoord.y, normalizedCenterCoord.z);

                //Increments emission integrator
                IntensityIntegrator+=((double) emission_val) * RP->StepSize;
                
                if (*IntegratorMode == EmissionOnly){
                    //This will only integrate the emission field (i.e. volume rendering)
                    rayPosition_R.x=rayPosition_R.x+rayDirection_T.x*RP->StepSize;
                    rayPosition_R.y=rayPosition_R.y+rayDirection_T.y*RP->StepSize;
                    rayPosition_R.z=rayPosition_R.z+rayDirection_T.z*RP->StepSize;
                } else if (*IntegratorMode == EmissionAndRefractionRK4){
                    //This will integrate the emission field as it deflects the rays due to IoR gradients, using the RK4 method by Sharma et al 1982

                    //Computes the vectors A, B, C in eq. 13
                    D = compute_Dfn_nGradn(rayPosition_R, RP); //Computes the right-hand side of equation (10)
                    A.x = D.x*RP->StepSize; A.y = D.y*RP->StepSize; A.z = D.z*RP->StepSize;
                    tempR.x = rayPosition_R.x + RP->StepSize*rayDirection_T.x/2 + A.x*RP->StepSize/8; tempR.y = rayPosition_R.y + RP->StepSize*rayDirection_T.y/2 + A.y*RP->StepSize/8; tempR.z = rayPosition_R.z + RP->StepSize*rayDirection_T.z/2 + A.z*RP->StepSize/8;
                    tempD = compute_Dfn_nGradn(tempR, RP); 
                    B.x = tempD.x*RP->StepSize; B.y = tempD.y*RP->StepSize; B.z = tempD.z*RP->StepSize;
                    tempR.x = rayPosition_R.x + RP->StepSize*rayDirection_T.x + B.x*RP->StepSize/2; tempR.y = rayPosition_R.y + RP->StepSize*rayDirection_T.y + B.y*RP->StepSize/2; tempR.z = rayPosition_R.z + RP->StepSize*rayDirection_T.z + B.z*RP->StepSize/2; 
                    tempD = compute_Dfn_nGradn(tempR, RP); 
                    C.x = tempD.x*RP->StepSize; C.y = tempD.y*RP->StepSize; C.z = tempD.z*RP->StepSize; 

                    //Steers the beam
                    rayPosition_R.x += RP->StepSize * (rayDirection_T.x + (A.x + 2*B.x)/6);
                    rayPosition_R.y += RP->StepSize * (rayDirection_T.y + (A.y + 2*B.y)/6);
                    rayPosition_R.z += RP->StepSize * (rayDirection_T.z + (A.z + 2*B.z)/6);

                    rayDirection_T.x += (A.x + 4*B.x + C.x)/6;
                    rayDirection_T.y += (A.y + 4*B.y + C.y)/6;
                    rayDirection_T.z += (A.z + 4*B.z + C.z)/6;
                    
                } else if (*IntegratorMode == EmissionAndRefractionEuler){
                    D = compute_Dfn_nGradn(rayPosition_R, RP); //Computes the right-hand side of equation (10)

                    rayPosition_R.x += rayDirection_T.x * RP->StepSize;
                    rayPosition_R.y += rayDirection_T.y * RP->StepSize;
                    rayPosition_R.z += rayDirection_T.z * RP->StepSize;

                    rayDirection_T.x += D.x * RP->StepSize;
                    rayDirection_T.y += D.y * RP->StepSize;
                    rayDirection_T.z += D.z * RP->StepSize;                      
                }
            }while(isInsideBox(rayPosition_R, RP));  
        }
    }

    renderedImg[(yPixel * CP->ImageWidthPixels) + xPixel] = IntensityIntegrator;
    return;
}

#pragma endregion



// ====================================================================================== 
// ====================================================================================== 
// ==================================Main Function======================================= 
// ====================================================================================== 
// ====================================================================================== 

int main() {
    vector<CameraParameters> CameraConfigVector;
    RendererParameters RenderConfig; 

    //*to implement* : Read input argument to main function; validate input filename and whether it exists
    //*to implement* : Read RP_XX parameters (renderer parameters)

    //Reads input file to configure cameras
    printf("Reading Input Parameter File...\n");
    string fileName = "Arguments.conf";
    if (!ParseInputParameterFile(fileName, CameraConfigVector, RenderConfig)){
        //Aborts; file format is wrong.
        printf("Error reading input file! Aborting.\n");
        return 0;
    }

    //Defines the size of the grid step for integration
    RenderConfig.GridDelta = RenderConfig.BoxSize/BoxDataDim;
    RenderConfig.StepSize = RenderConfig.BoxSize/(BoxDataDim*2);

    clock_t t0, t;
    t0 = clock();

    printf("Allocating CPU Memory...\n");
    //Configure Renderer
    RendererParameters *d_RenderConfig;
    cudaMalloc(&d_RenderConfig, sizeof(RendererParameters));
    cudaMemcpy(d_RenderConfig, &RenderConfig, sizeof(RendererParameters), cudaMemcpyHostToDevice);
    
    // Allocate CPU memory
   float *boxIOR;   float *boxEmission;    
   int boxArraySize = sizeof(float) * BoxDataDim * BoxDataDim * BoxDataDim;
   boxIOR = (float*)malloc(boxArraySize);
   boxEmission = (float*)malloc(boxArraySize);

   //Fills box with data
   double xLoc, yLoc, zLoc;
   double R, T; double temp;
   bool Inside;
   int idxBox;
   for (int xx=0; xx<BoxDataDim; xx++){ 
        xLoc = ((((double) xx)/BoxDataDim) - 0.5)*RenderConfig.BoxSize;
        for (int yy=0; yy<BoxDataDim; yy++){
            yLoc = ((((double) yy)/BoxDataDim) - 0.5)*RenderConfig.BoxSize;
            for (int zz=0; zz<BoxDataDim; zz++){
                zLoc = ((((double) zz)/BoxDataDim) - 0.5)*RenderConfig.BoxSize;
                idxBox = xx + yy*BoxDataDim + zz*BoxDataDim*BoxDataDim;

                //Spiraling control volume
                const double n = 5; const double kr = 500; const double kt = 5; const double kz=250; const double r0 = 0.02;
                R = sqrt(xLoc*xLoc + yLoc*yLoc);
                T = atan2(yLoc, xLoc);
                temp = exp(-(abs(pow(R/r0,5))));
                temp = temp * (1 - cos(R*kr)) * (1 + cos(kt * T + kz * zLoc));

                boxIOR[idxBox]=1.0f + 0.005 * temp;
                boxEmission[idxBox]=temp;

                /*
                //grid of transparent cylinders IOR test
                Inside = false;              
                for (double gridz=-0.04; gridz<=0.04; gridz+=0.02){
                    for (double gridy=-0.04; gridy<=0.04; gridy+=0.02){
                        //Selects one marker to be origin
                        R = sqrt((yLoc-gridy)*(yLoc-gridy) + (zLoc-gridz)*(zLoc-gridz)); //Grid circles

                        Inside = Inside || (R<0.004);                   
                    }
                }
                if (Inside){
                    boxIOR[idxBox]=1.0005f;
                } else {
                    boxIOR[idxBox]=1.0f;
                }*/

                /*
                //Big cylinder
                //R = sqrt(xLoc*xLoc + yLoc*yLoc + zLoc*zLoc); //Sphere
                R = sqrt(zLoc*zLoc + yLoc*yLoc); //Cylinder
                //R = max(abs(xLoc), max(abs(yLoc), abs(zLoc))); //Box
                Inside = R<0.02;    */
                
                /*
                //Calibration Grid
                Inside = false;
                const double sq3 = sqrt(3);
                double dotR = 0.002, dotT = 0.0002, dotStart = -0.04, dotEnd = 0.04, dotSpacing = 0.008;
                for (double gridx=dotStart; gridx<=dotEnd; gridx+=dotSpacing){
                    for (double gridy=dotStart; gridy<=dotEnd; gridy+=dotSpacing){
                        //Selects one marker to be origin
                        if ((gridx == dotEnd) && (gridy == dotEnd)){
                            R = max(max((xLoc-gridx)+(yLoc-gridy)*sq3,(xLoc-gridx)-(yLoc-gridy)*sq3),(-2)*(xLoc-gridx)); //This makes a triangle
                            T = sqrt(zLoc*zLoc);//Grid thickness
                            
                            Inside = Inside || (R<(dotR*sq3) && T<dotT);    
                        }else{
                            R = sqrt((yLoc-gridy)*(yLoc-gridy) + (xLoc-gridx)*(xLoc-gridx)); //Grid circles
                            T = sqrt(zLoc*zLoc);//Grid thickness

                            Inside = Inside || (R<dotR && T<dotT);    
                        }                    
                    }
                } */
                
                /*
                if (Inside){
                    boxIOR[idxBox]=1.0f;
                    boxEmission[idxBox]=1.0f;
                }else{
                    boxIOR[idxBox]=1.0f;
                    boxEmission[idxBox]=0.0f;
                }*/
                

            }
        }
   }

    t = clock() - t0;
    double time_CPU = ((double)t)/CLOCKS_PER_SEC; // in seconds
    printf("CPU Time: %f s\n",time_CPU);

    t0 = clock();
    //Loads the 3D texture to memory
    cudaExtent extent;	extent.width = BoxDataDim;	extent.height = BoxDataDim; extent.depth = BoxDataDim;
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    cudaMalloc3DArray(&d_boxIOR,&desc,extent,cudaArrayDefault);
    cudaMalloc3DArray(&d_boxEmission,&desc,extent,cudaArrayDefault);

    cudaMemcpy3DParms copyParams = {0};
    copyParams.srcPtr = make_cudaPitchedPtr(boxIOR, extent.width*sizeof(float), extent.width, extent.height);
    copyParams.dstArray = d_boxIOR;
    copyParams.extent = extent;
    copyParams.kind = cudaMemcpyHostToDevice;
    cudaMemcpy3D(&copyParams);

    cudaMemcpy3DParms copyParams2 = {0};
    copyParams2.srcPtr = make_cudaPitchedPtr(boxEmission, extent.width*sizeof(float), extent.width, extent.height);
    copyParams2.dstArray = d_boxEmission;
    copyParams2.extent = extent;
    copyParams2.kind = cudaMemcpyHostToDevice;
    cudaMemcpy3D(&copyParams2);

    IORtexture.addressMode[0] = cudaAddressModeClamp;
    IORtexture.addressMode[1] = cudaAddressModeClamp; 
    IORtexture.addressMode[2] = cudaAddressModeClamp; 
    IORtexture.filterMode = cudaFilterModeLinear;
    IORtexture.normalized = true;
    cudaBindTextureToArray(IORtexture, d_boxIOR, desc);
    
    EmissionTexture.addressMode[0] = cudaAddressModeClamp;
    EmissionTexture.addressMode[1] = cudaAddressModeClamp; 
    EmissionTexture.addressMode[2] = cudaAddressModeClamp; 
    EmissionTexture.filterMode = cudaFilterModeLinear;
    EmissionTexture.normalized = true;
    cudaBindTextureToArray(EmissionTexture, d_boxEmission, desc);
    cudaDeviceSynchronize();

    //Allocates memory for the boxes
    cudaMalloc(&d_boxIOR, boxArraySize);
    cudaMalloc(&d_boxEmission, boxArraySize);
    cudaDeviceSynchronize();

    printf("Raytracer - 3D Texture to GPU - OK\n");

    
    printf("Total Number of Cameras: %d\n", CameraConfigVector.size());
    printf("====================================================\n");
    for (int currentCamera = 0; currentCamera < CameraConfigVector.size(); currentCamera++){
        printf("=============Rendering Camera %d =============\n", currentCamera);
        //Configure Camera
        CameraParameters CameraConfig;  CameraParameters *d_CameraConfig;
        CameraConfig = CameraConfigVector[currentCamera]; //Assigns current camera view to this camera
        InitializeCameraRotationMatrix(CameraConfig);

        cudaMalloc(&d_CameraConfig, sizeof(CameraParameters));
        cudaMemcpy(d_CameraConfig, &CameraConfig, sizeof(CameraParameters), cudaMemcpyHostToDevice);

        // Allocate CPU memory
        double *renderedImg; double *d_renderedImg; 
        int arraySize = sizeof(double) * CameraConfig.ImageWidthPixels * CameraConfig.ImageHeightPixels;
        renderedImg = (double*)malloc(arraySize);

        // Loads other variables to GPU Memory
        cudaMalloc(&d_renderedImg, arraySize);
        cudaMemcpy(d_renderedImg, renderedImg, arraySize, cudaMemcpyHostToDevice);

        cudaDeviceSynchronize();
        
        printf("Raytracer - Memory CPU to GPU - OK\n");


        //Presizes Kernel size
        dim3 threadsPerBlock(RenderConfig.NumberOfThreadsPerSide, RenderConfig.NumberOfThreadsPerSide);
        dim3 numBlocks(ceil(CameraConfig.ImageWidthPixels / (double) threadsPerBlock.x), ceil(CameraConfig.ImageHeightPixels / (double) threadsPerBlock.y));   

        curandState *d_state;
        cudaMalloc(&d_state, threadsPerBlock.x * threadsPerBlock.y * numBlocks.x * numBlocks.y); //Preallocates slightly more to ensure no memory access error happens.
        
        //int Integrator_Mode = EmissionOnly; 
        int Integrator_Mode = EmissionAndRefractionRK4; 
        int *d_Integrator_Mode;
        cudaMalloc(&d_Integrator_Mode, sizeof(int)); 
        cudaMemcpy(d_Integrator_Mode, &Integrator_Mode, sizeof(int), cudaMemcpyHostToDevice);
        
        //Apply Raytracer Kernel
        initRng<<<numBlocks, threadsPerBlock>>>(d_state, d_RenderConfig); //initializes Random generator
        traceRays<<<numBlocks, threadsPerBlock>>>(d_renderedImg, d_RenderConfig, d_CameraConfig, d_state, d_Integrator_Mode);

        cudaDeviceSynchronize();
        printf("Raytracer - Raytracing - OK\n");

        //Extracts array from GPU Memory
        cudaMemcpy(renderedImg, d_renderedImg, arraySize, cudaMemcpyDeviceToHost); 
        
        t = clock() - t0;
        double time_memory2 = ((double)t)/CLOCKS_PER_SEC; // in seconds
        printf("Raytracer - GPU Time: %f s\n",time_memory2);

        //Writes the image out as a bitmap
        cimg_library::CImg<double> c_img(CameraConfig.ImageWidthPixels,CameraConfig.ImageHeightPixels); 
        cimg_forXY(c_img,x,y) {c_img(x,y) = renderedImg[(y * CameraConfig.ImageWidthPixels) + x];}
        c_img.normalize(0,255);

        string renderFile = "Render_Camera_";
        renderFile.append(to_string(currentCamera));
        renderFile.append(".bmp");
        printf("Filename = %s \n",renderFile.c_str());
        c_img.save(renderFile.c_str());

        //Frees memory (Temporary camera variables)
        free(renderedImg); cudaFree(d_renderedImg); cudaFree(d_CameraConfig); 
        
    }
    printf("====================================================\n");

    //Frees memory (Heavy stuff)
    free(boxIOR); free(boxEmission); cudaFree(d_boxIOR); cudaFree(d_boxEmission); cudaFree(d_RenderConfig); 
    
    return 0;
}





