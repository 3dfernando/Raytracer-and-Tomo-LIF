//==============================================================
//==============================================================
//====================CUDA ART Tomography=======================
//==============================================================
//==============================================================
//Developed by Fernando Zigunov and John Charonko (2023) - Extreme Fluids Group - Los Alamos National Laboratory
#pragma once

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
#include <algorithm>
#define cimg_display 0        // No need for X11 stuff
#include "CImg.h"

//using namespace cimg_library;
using namespace std;

#define PI 3.141592653589793

#define MaxCameras 256 //Maximum number of cameras possible in the file (256 is already egregious!!)
#define PaddingVoxels 5 //Number of voxels to be discarded when computing the cross-correlation quality

#define ART 0 //Flag to indicate the algorithm to use
#define SART 1 //Flag to indicate the algorithm to use
#define MART 2 //Flag to indicate the algorithm to use

#define EmissionOnly 0 //Flag to indicate the TraceRays integrator to simulate only emission
#define EmissionAndRefractionRK4 1 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients
#define EmissionAndRefractionEuler 2 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients

#define RAYTRACE 0 //Flag to indicate the round of the tomography algorithm
#define UPDATEVOXELS 1 //Flag to indicate the round of the tomography algorithm

#define ZEROS 0 //Flags defining the volume phantoms
#define ONES 1 //Flags defining the volume phantoms

// ====================Structure Definitions================ 
//****note: all units are assumed to be in meters****
#pragma region
typedef struct {
                int NumberOfThreadsPerSide = 8;
                int NumberOfFrames = 1; //Number of tomography frames to analyze
                int RaysTracedPerPixel = 100; 
                int ReconstructionIterations = 1; //Number of reconstruction iterations on the Tomography algorithm
                int TomographyAlgorithm = 0; //Tomography Algorithm Used
                double gammaRelaxationFactor = 0.1; //Relaxation factor for the ART algorithm
                double BoxSize = 0.1; //Size of the box where 3D data is contained within [m]
                int BoxGridPoints = 128; //Number of grid points in the box
                string BoxOutputFile; //Contains the string with the box data file.
                string CameraFileName; //Contains the string with the camera file name structure for the tomography algorithm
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

typedef struct {
                int BoxGridSize = 512; // Number of data points in the box (Box is the same size in all 3 directions)
                vector<float> IOR_Field; //Stores the 3D data with the IOR field in the CPU memory
                vector<float> Emission_Field; //Stores the 3D data with the IOR field in the CPU memory
               } BoxContents; // Structure to hold the contents of the 3D box (IOR field and Emission Field)

typedef struct {
                int Height = 0;
                int Width = 0;
                vector<double> Image;
               } ImageContainer; // Structure to hold the images

typedef struct {
                float coeffs[8];
                long long indices[8];
               } coeffList; //List to hold the coefficients of the trilinear interpolation for the ART/MART reconstruction update functions

#pragma endregion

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

__device__ __host__ float RandBetween(float LO, float HI) {
    //Generates a random float between LO and HI, inclusive.
    //https://stackoverflow.com/questions/686353/random-float-number-generation
    float R = LO + static_cast <float> (rand()) / (static_cast <float> (RAND_MAX / (HI - LO)));
    return R;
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

void PerturbCamera(CameraParameters& CP, float PerturbationRatio) {
    //This function adds uncertainty to the camera position.
    CP.cameraSensorPosition.x += PerturbationRatio * CP.cameraSensorPosition.x * RandBetween(-1, 1);
    CP.cameraSensorPosition.y += PerturbationRatio * CP.cameraSensorPosition.y * RandBetween(-1, 1);
    CP.cameraSensorPosition.z += PerturbationRatio * CP.cameraSensorPosition.z * RandBetween(-1, 1);

    CP.cameraTarget.x += PerturbationRatio * CP.cameraTarget.x * RandBetween(-1, 1);
    CP.cameraTarget.y += PerturbationRatio * CP.cameraTarget.y * RandBetween(-1, 1);
    CP.cameraTarget.z += PerturbationRatio * CP.cameraTarget.z * RandBetween(-1, 1);

    CP.lensFocalLength += PerturbationRatio * CP.lensFocalLength * RandBetween(-1, 1);

    printf("f=%f\n", CP.lensFocalLength);
}

bool iequals(const string& a, const string& b)
{
    //https://stackoverflow.com/questions/11635/case-insensitive-string-comparison-in-c
    return std::equal(a.begin(), a.end(),
                      b.begin(), b.end(),
                      [](char a, char b) {
                          return tolower(a) == tolower(b);
                      });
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

bool replace(std::string& str, const std::string& from, const std::string& to) {
    //https://stackoverflow.com/questions/3418231/replace-part-of-a-string-with-another-string
    size_t start_pos = str.find(from);
    if(start_pos == std::string::npos)
        return false;
    str.replace(start_pos, from.length(), to);
    return true;
}

void CameraFileName(string &GenericString, int CameraIndex, int FrameIndex){
    //Converts the generic input string (i.e., Image<Camera>) into a numbered string (i.e., Image0)
    replace(GenericString, "<Camera>", to_string(CameraIndex));
    replace(GenericString, "<camera>", to_string(CameraIndex));  
    replace(GenericString, "<Frame>", to_string(FrameIndex));    
    replace(GenericString, "<frame>", to_string(FrameIndex));  
    return; 
}

void OutputFileName(string &GenericString, int FrameIndex){
    //Converts the generic input string (i.e., Image<Camera>) into a numbered string (i.e., Image0)
    replace(GenericString, "<Frame>", to_string(FrameIndex));    
    replace(GenericString, "<frame>", to_string(FrameIndex));  
    return; 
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
        printf("Unable to open input file!");
        return false;
    }
    string currentLine;
    int lineNumber = 0;
    while (getline(fileRead, currentLine))
    {
        //Goes through the file, line by line.
        vector<string> words = split(currentLine, ' '); //Splits string into its "words"

        printf("===line #%d: ", lineNumber+1); //Prints out line for debugging purposes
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
            }else if (words[0].compare("RP_TomographyAlgorithm") == 0) {
                printf("Parameter 'RP_TomographyAlgorithm' identified. \n");
                if (words.size() >= 2) {
                    if (words[1].compare("ART") == 0) {
                        RP.TomographyAlgorithm = ART;
                    }else if (words[1].compare("MART") == 0) {
                        RP.TomographyAlgorithm = MART;
                    }else {
                        RP.TomographyAlgorithm = ART; //Defaults to ART
                    }
                    
                    printf("RendererParameters.TomographyAlgorithm = %d.\n", RP.TomographyAlgorithm);
                }
                else {
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxSize") == 0){
                printf("Parameter 'RP_BoxSize' identified. \n");
                if (words.size()>=2){
                    RP.BoxSize = stod(words[1]);
                    printf("RendererParameters.BoxSize = %f.\n", RP.BoxSize);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxGridPoints") == 0){
                printf("Parameter 'RP_BoxGridPoints' identified. \n");
                if (words.size()>=2){
                    RP.BoxGridPoints = stoi(words[1]);
                    printf("RendererParameters.RP_BoxGridPoints = %d.\n", RP.BoxGridPoints);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_GammaRelaxation") == 0){
                printf("Parameter 'RP_GammaRelaxation' identified. \n");
                if (words.size()>=2){
                    RP.gammaRelaxationFactor = stod(words[1]);
                    printf("RendererParameters.GammaRelaxation = %f.\n", RP.gammaRelaxationFactor);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_ReconstructionIterations") == 0){
                printf("Parameter 'RP_ReconstructionIterations' identified. \n");
                if (words.size()>=2){
                    RP.ReconstructionIterations = stoi(words[1]);
                    printf("RendererParameters.ReconstructionIterations = %d.\n", RP.ReconstructionIterations);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxOutputFile") == 0){
                printf("Parameter 'RP_BoxOutputFile' identified. \n");
                if (words.size()>=2){
                    RP.BoxOutputFile = words[1];
                    printf("RendererParameters.RP_BoxOutputFile = %s.\n", RP.BoxOutputFile.c_str());
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_CameraFileName") == 0){
                printf("Parameter 'RP_CameraFileName' identified. \n");
                if (words.size()>=2){
                    RP.CameraFileName = words[1];
                    printf("RendererParameters.RP_CameraFileName = %s.\n", RP.CameraFileName.c_str());
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("Glowbox_FrameCount") == 0){
                printf("Parameter 'Glowbox_FrameCount' identified. \n");
                if (words.size()>=2){
                    RP.NumberOfFrames = stoi(words[1]);
                    printf("RendererParameters.Glowbox_FrameCount = %d.\n", RP.NumberOfFrames);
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

float ReverseFloat(const float inFloat){
    //Reverses byte order
   float retVal;
   char *floatToConvert = ( char* ) & inFloat;
   char *returnFloat = ( char* ) & retVal;

   // swap the bytes into a temporary buffer
   returnFloat[0] = floatToConvert[3];
   returnFloat[1] = floatToConvert[2];
   returnFloat[2] = floatToConvert[1];
   returnFloat[3] = floatToConvert[0];

   return retVal;
}

bool SaveVTK(string fileName, float *boxEmission, RendererParameters *RP){
    //Writes a VTK file containing the volume data computed by the ART algorithm.
     ofstream fileWrite(fileName, std::ios::binary);

    if(!fileWrite) {
        printf("Error opening the VTK file for output!\n");
        return false;
    }
    string stringOut = "# vtk DataFile Version 2.0\n"; //header
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

    stringOut = "ART Reconstruction of Emission Field\n"; //file description
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

    stringOut = "BINARY\n"; //Binary flag
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

    stringOut = "DATASET RECTILINEAR_GRID\n"; //DATASET flag
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

    stringOut = "DIMENSIONS "; stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append(" ");  //Dimensions of data
    stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append(" ");
    stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append("\n");
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

//----Coordinates---
    float Coord;
    float* CoordList; CoordList = new float[RP->BoxGridPoints];
    for(int i=0; i<RP->BoxGridPoints; i++){
        Coord = (((float) i + 0.5f) / RP->BoxGridPoints - 0.5f) * RP->BoxSize;
        //Flips endianness
        CoordList[i] = ReverseFloat(Coord);
    }

    stringOut = "X_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordList, sizeof(float) * RP->BoxGridPoints); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character
    
    stringOut = "Y_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordList, sizeof(float) * RP->BoxGridPoints); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character
    
    stringOut = "Z_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordList, sizeof(float) * RP->BoxGridPoints); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character

    stringOut = "POINT_DATA "; stringOut.append(to_string(RP->BoxGridPoints * RP->BoxGridPoints * RP->BoxGridPoints)); stringOut.append("\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
//----Scalar field---
    stringOut = "SCALARS EMISSION float\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); 
    stringOut = "LOOKUP_TABLE default\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); 

    //We have to flip endianness of the data prior to writing
    for(int i=0; i<(RP->BoxGridPoints * RP->BoxGridPoints * RP->BoxGridPoints); i++){
        boxEmission[i] = ReverseFloat(boxEmission[i]);
    }
    fileWrite.write((char*) boxEmission, sizeof(float) * RP->BoxGridPoints * RP->BoxGridPoints * RP->BoxGridPoints); //write the binary data for the emission field

    fileWrite.close();
    printf("Successfully saved VTK file!\n");
    return true;
}

void FillBox(float* boxEmission, int BoxContents, RendererParameters RenderConfig) {
    //Fills the 3D box with one of the objects as dictated by BoxContents
    double xLoc, yLoc, zLoc;
    int idxBox;
        //Reference control volumes
        for (int zz = 0; zz < RenderConfig.BoxGridPoints; zz++) {
            zLoc = ((((double)zz) / RenderConfig.BoxGridPoints) - 0.5) * RenderConfig.BoxSize;
            for (int yy = 0; yy < RenderConfig.BoxGridPoints; yy++) {
                yLoc = ((((double)yy) / RenderConfig.BoxGridPoints) - 0.5) * RenderConfig.BoxSize;
                for (int xx = 0; xx < RenderConfig.BoxGridPoints; xx++) {
                    xLoc = ((((double)xx) / RenderConfig.BoxGridPoints) - 0.5) * RenderConfig.BoxSize;
                    idxBox = xx + yy * RenderConfig.BoxGridPoints + zz * RenderConfig.BoxGridPoints * RenderConfig.BoxGridPoints;

                    if (BoxContents==ZEROS) {
                        boxEmission[idxBox] = 0.0f;
                    }
                    else if (BoxContents==ONES) {
                        boxEmission[idxBox] = 1.0f;
                    }
                    else {
                        boxEmission[idxBox] = 0.0f;
                    }
                }
            }
        }
}

#pragma endregion

// ====================GPU CUDA Function Kernels================
#pragma region
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); } //https://stackoverflow.com/questions/14038589/what-is-the-canonical-way-to-check-for-errors-using-the-cuda-runtime-api
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"\nGPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__device__ float atomicMul(float* address, float val){
    //Implementation of atomic multiplication
    //See https://stackoverflow.com/questions/43354798/atomic-multiplication-and-division
    int* address_as_int = (int*)address;
    int old = *address_as_int;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_int, assumed, __float_as_int(val * __int_as_float(assumed)));
    } while (assumed != old); 
    return __int_as_float(old);
}

__device__ static float atomicMax(float* address, float val){
    //https://stackoverflow.com/questions/17399119/how-do-i-use-atomicmax-on-floating-point-values-in-cuda
    int* address_as_int = (int*)address;
    int old = *address_as_int;
    int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_int, assumed,__float_as_int(::fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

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

__device__ float interpolateTexture_TomoReconstruction(float *boxEmission, float3 normalizedCoord, coeffList &CL, RendererParameters* RP){
    //function returns a similar result to tex3D (trilinear interpolation)
    float xIdx = (RP->BoxGridPoints-1) * normalizedCoord.x; float yIdx = (RP->BoxGridPoints - 1) * normalizedCoord.y; float zIdx = (RP->BoxGridPoints - 1) * normalizedCoord.z; //Uses the boxsize minus one, as 1 represents the end of the box (i.e., the array is from 0 to RP->BoxGridPoints-1)

    float x0 = floor(xIdx); float x1 = x0 + 1;
    float y0 = floor(yIdx); float y1 = y0 + 1;
    float z0 = floor(zIdx); float z1 = z0 + 1;
    float xd, yd, zd;

    if ((x1 >= RP->BoxGridPoints || y1 >= RP->BoxGridPoints || z1 >= RP->BoxGridPoints) || (x0 < 0 || y0 < 0 || z0 < 0)){
        //Outside of bounds; 
        return nanf("");
    }
    else {
        //Inside of bounds, interpolates normally
        xd = (xIdx - x0) / (x1 - x0);
        yd = (yIdx - y0) / (y1 - y0);
        zd = (zIdx - z0) / (z1 - z0);

        //Finds corners of the cube
        CL.indices[0] = (long long)((long long)x0 + (long long)y0 * (long long)RP->BoxGridPoints + (long long)z0 * (long long) RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[1] = (long long)((long long)x0 + (long long)y0 * (long long)RP->BoxGridPoints + (long long)z1 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[2] = (long long)((long long)x0 + (long long)y1 * (long long)RP->BoxGridPoints + (long long)z0 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[3] = (long long)((long long)x0 + (long long)y1 * (long long)RP->BoxGridPoints + (long long)z1 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[4] = (long long)((long long)x1 + (long long)y0 * (long long)RP->BoxGridPoints + (long long)z0 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[5] = (long long)((long long)x1 + (long long)y0 * (long long)RP->BoxGridPoints + (long long)z1 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[6] = (long long)((long long)x1 + (long long)y1 * (long long)RP->BoxGridPoints + (long long)z0 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);
        CL.indices[7] = (long long)((long long)x1 + (long long)y1 * (long long)RP->BoxGridPoints + (long long)z1 * (long long)RP->BoxGridPoints * (long long) RP->BoxGridPoints);

        //Find corner values
        float e000 = boxEmission[CL.indices[0]];
        float e001 = boxEmission[CL.indices[1]];
        float e010 = boxEmission[CL.indices[2]];
        float e011 = boxEmission[CL.indices[3]];
        float e100 = boxEmission[CL.indices[4]];
        float e101 = boxEmission[CL.indices[5]];
        float e110 = boxEmission[CL.indices[6]];
        float e111 = boxEmission[CL.indices[7]];

        //Computes and populates coefficient list       (Multiplies by StepSize because we do that when we integrate the emission)  
        CL.coeffs[0] = (1 - xd) * (1 - yd) * (1 - zd) * RP->StepSize; //000
        CL.coeffs[1] = (1 - xd) * (1 - yd) * zd * RP->StepSize; //001
        CL.coeffs[2] = (1 - xd) * yd * (1 - zd) * RP->StepSize; //010
        CL.coeffs[3] = (1 - xd) * yd * zd * RP->StepSize; //011
        CL.coeffs[4] = xd * (1 - yd) * (1 - zd) * RP->StepSize; //100
        CL.coeffs[5] = xd * (1 - yd) * zd * RP->StepSize; //101
        CL.coeffs[6] = xd * yd * (1 - zd) * RP->StepSize; //110
        CL.coeffs[7] = xd * yd * zd * RP->StepSize; //111

        float e = e000 * CL.coeffs[0] + e001 * CL.coeffs[1] + e010 * CL.coeffs[2] + e011 * CL.coeffs[3] + e100 * CL.coeffs[4] + e101 * CL.coeffs[5] + e110 * CL.coeffs[6] + e111 * CL.coeffs[7];

        return e;
    }
    
}

__global__ void traceRays_TomoReconstruction(float *boxEmission, double *measuredImg, RendererParameters *RP, CameraParameters *CP, curandState *state, int *IntegratorMode, int *TomographyAlgorithm) {
    int idxForRand = threadIdx.x * RP->NumberOfThreadsPerSide + threadIdx.y;

    int xPixel = blockIdx.x * blockDim.x + threadIdx.x;
    int yPixel = blockIdx.y * blockDim.y + threadIdx.y;  

    if ((xPixel >= CP->ImageWidthPixels) || (yPixel >= CP->ImageHeightPixels)){ return; } //Idles if pixels beyond camera sensor size    

    //Raytracing loop
    double IntensityIntegrator = 0.0f;
    double Norm2_Coefficients = 0.0f; //Integrator for the coefficient norm for the correction step of the ART algorithm
    float Max_Coefficient = 0.0f; //Maximum value of all coefficients for the correction step of the MART algorithm

    double rLens, thetaLens; //For randomly sampling rays on lens
    double rayPhi1, rayTheta1; //Ray angles for transfer matrix, at the sensor
    double rayx2, rayPhi2, rayy2, rayTheta2; //Ray angles for transfer matrix, at the lens (sensor side)
    double rayx3, rayPhi3, rayy3, rayTheta3; //Ray angles for transfer matrix, at the lens (image side)
    
    double3 ray_rot, rayDir_rot;
    double intersectionDistance;
    
    //======= This tomography reconstruction implementation is more computationally intensive but it allows for full raytracing.=====

    for (int round = 0; round < 2; round ++){
        //======== ROUND 1: Raytrace with the current volume; pre-compute the coefficients for Tomography and the norm of the coefficients=======
        //======== ROUND 2: Raytrace, but update the emission field with the tomography algorithm=======

        for (int ray = 0; ray<(RP->RaysTracedPerPixel); ray++){
            //Randomly samples rays
            double lensDiameter = 0; // CP->lensFocalLength / CP->lensFnumber; // For tomography, we'll use infinite f number
            rLens = sqrt(curand_uniform(&state[idxForRand])) * (lensDiameter/2);        
            thetaLens = curand_uniform(&state[idxForRand]) * 2 * PI; 

            //rLens = 0; thetaLens = 0;

            //Defines where rays are coming from
            double rayx1 = ((((double) xPixel+0.5)/(CP->ImageWidthPixels))-0.5) * (CP->sensorWidth); //Adds 0.5 to the pixel (x,y) indices to consider the physical center of the pixel
            double rayy1 = ((((double) yPixel+0.5)/(CP->ImageHeightPixels))-0.5) * (CP->sensorHeight);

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
                //Initializes the integrator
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
                coeffList CL;

                do{
                    normalizedCenterCoord = {(float) (rayPosition_R.x/RP->BoxSize + 0.5), (float) (rayPosition_R.y/RP->BoxSize + 0.5), (float) (rayPosition_R.z/RP->BoxSize + 0.5)};
                    emission_val = interpolateTexture_TomoReconstruction(boxEmission, normalizedCenterCoord, CL, RP);

                    if (!isnan(emission_val) && !isinf(emission_val)){
                        //Only applies changes when we have valid values in the emission field (i.e., we're inside the box)
                        if (round == RAYTRACE){
                            //Increments emission integrator
                            IntensityIntegrator+=((double) emission_val);
                            //IntensityIntegrator += ((double)emission_val) * RP->StepSize;
                            //Increments the coefficient norm
                            int ii=0;
                            while(ii<8){
                                Norm2_Coefficients += CL.coeffs[ii] * CL.coeffs[ii];
                                //Updates the value of the maximum coefficient
                                atomicMax(&Max_Coefficient, CL.coeffs[ii]);
                                //Max_Coefficient = max(Max_Coefficient, CL.coeffs[ii]);
                                
                                ii++;
                            }
                        }
                        else if (round == UPDATEVOXELS) {
                            //Computes projection error
                            if (*TomographyAlgorithm == ART) {
                                //Uses the ART update function
                                if (Norm2_Coefficients > 0) { //Only updates voxels if there are any voxels that cross the pixel considered
                                    float errorProjection = (float)(measuredImg[(yPixel * CP->ImageWidthPixels) + xPixel] / 256.0f - IntensityIntegrator); //Projection error (p_i-A*g)

                                    //Performs the correction of the voxels in the emission field
                                    int ii = 0;
                                    while (ii < 8) {
                                        float correction = (errorProjection * CL.coeffs[ii] / ((float)Norm2_Coefficients)) * ((float)RP->gammaRelaxationFactor);

                                        //boxEmission[CL.indices[ii]] += correction;
                                        atomicAdd(&boxEmission[CL.indices[ii]], correction);
                                        if (boxEmission[CL.indices[ii]] < 0.0f) {
                                            boxEmission[CL.indices[ii]] = 0.0f; //only allows positive emission
                                        }
                                        ii++;
                                    }
                                }
                                else {
                                    return;
                                }
                            }
                            else if (*TomographyAlgorithm == MART) {
                                //Uses the MART update function
                                if (Max_Coefficient > 0) { //Only updates voxels if there are any voxels that cross the pixel considered
                                    float errorProjection = (float)(measuredImg[(yPixel * CP->ImageWidthPixels) + xPixel] / (IntensityIntegrator * 256.0f)); //Projection error ratio (p_i/A*g)
                                    
                                    //Performs the correction of the voxels in the emission field
                                    int ii = 0;
                                    while (ii < 8) {
                                        //1. MART formulation 1
                                        //float correction = 1 - (RP->gammaRelaxationFactor * (1 - errorProjection));

                                        //2. MART formulation 2
                                        float correction = 1 - (RP->gammaRelaxationFactor * (CL.coeffs[ii] / Max_Coefficient) * (1 - errorProjection));

                                        //3. MART formulation 3
                                        //float power = RP->gammaRelaxationFactor * CL.coeffs[ii] / Max_Coefficient;
                                        //float correction = pow(errorProjection, power);

                                        if (correction > 0) {
                                            //Does not correct if it will make emission negative somehow
                                            atomicMul(&boxEmission[CL.indices[ii]], correction);
                                        }

                                        if (isinf(boxEmission[CL.indices[ii]]) || isnan(boxEmission[CL.indices[ii]])) {
                                            boxEmission[CL.indices[ii]] = 1.0f;
                                        }

                                        ii++;
                                    }
                                }
                                else {
                                    return;
                                }
                            }
                        }
                    }                    
                    
                    if (*IntegratorMode == EmissionOnly){
                        //This will only integrate the emission field (i.e. volume rendering)
                        rayPosition_R.x=rayPosition_R.x+rayDirection_T.x*RP->StepSize;
                        rayPosition_R.y=rayPosition_R.y+rayDirection_T.y*RP->StepSize;
                        rayPosition_R.z=rayPosition_R.z+rayDirection_T.z*RP->StepSize;
                    }/* else if (*IntegratorMode == EmissionAndRefractionRK4){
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
                    }*/
                }while(isInsideBox(rayPosition_R, RP));  
            }
        }
    }

    return;
}

__global__ void blurVolume(float *boxEmission, int *blurSize, RendererParameters *RP){
    //Performs a blur in the volume to eliminate high-frequency features.
    int xVoxel = blockIdx.x * blockDim.x + threadIdx.x; int xVx;
    int yVoxel = blockIdx.y * blockDim.y + threadIdx.y; int yVx;
    int zVoxel = blockIdx.z * blockDim.z + threadIdx.z; int zVx;
    
    if ((xVoxel >= RP->BoxGridPoints) || (yVoxel >= RP->BoxGridPoints) || (zVoxel >= RP->BoxGridPoints)){
        //Idles if voxels beyond volume size
        return;
    } 

    float nValidVoxels = 0;
    float Accumulator = 0;
    bool OOB = false; //Is voxel Out of Bounds?
    for (int dx = -(*blurSize); dx<(*blurSize+1); dx++){
        xVx = xVoxel + dx;
        for (int dy = -(*blurSize); dy<(*blurSize+1); dy++){
            yVx = yVoxel + dy;
            for (int dz = -(*blurSize); dz<(*blurSize+1); dz++){
                zVx = zVoxel + dz;
                OOB = OOB || (xVx < 0) || (xVx >= RP->BoxGridPoints);
                OOB = OOB || (yVx < 0) || (yVx >= RP->BoxGridPoints);
                OOB = OOB || (zVx < 0) || (zVx >= RP->BoxGridPoints);
                if (!OOB){
                    nValidVoxels ++;
                    Accumulator += boxEmission[(long long) (xVx + yVx*RP->BoxGridPoints + zVx*RP->BoxGridPoints*RP->BoxGridPoints)];
                }
            }
        }
    }

    if (nValidVoxels>0){
        boxEmission[(long long) (xVoxel + yVoxel*RP->BoxGridPoints + zVoxel*RP->BoxGridPoints*RP->BoxGridPoints)] = Accumulator / nValidVoxels;
    }else{
        boxEmission[(long long) (xVoxel + yVoxel*RP->BoxGridPoints + zVoxel*RP->BoxGridPoints*RP->BoxGridPoints)] = 0;
    }
    
    return;
}

__global__ void VolumeSum(float* boxEmission, double* Sum, RendererParameters *RP) {
    //Computes the total sum of all voxels in the volume. Sum has to be double precision otherwise there will be no dynamic range to sum a large and a small number
    //Auxiliary function to compute the correlation coefficient
    int xVoxel = blockIdx.x * blockDim.x + threadIdx.x;
    int yVoxel = blockIdx.y * blockDim.y + threadIdx.y;
    int zVoxel = blockIdx.z * blockDim.z + threadIdx.z;

    if (xVoxel>=PaddingVoxels && yVoxel >= PaddingVoxels && zVoxel >= PaddingVoxels && xVoxel < (RP->BoxGridPoints - PaddingVoxels) && yVoxel < (RP->BoxGridPoints - PaddingVoxels) && zVoxel < (RP->BoxGridPoints - PaddingVoxels)) {
        float e = boxEmission[(long long)(xVoxel + yVoxel * RP->BoxGridPoints + zVoxel * RP->BoxGridPoints * RP->BoxGridPoints)];
        atomicAdd(Sum, (double)e);
    }
}

#pragma endregion



int main(){
    vector<CameraParameters> CameraConfigVector;
    RendererParameters RenderConfig; 

    //Reads input file to configure cameras
    printf("==============Reading Input Parameter File...==============\n");
    string fileName = "Arguments.conf";
    if (!ParseInputParameterFile(fileName, CameraConfigVector, RenderConfig)){
        //Aborts; file format is wrong.
        printf("Error reading input file! Aborting.\n");
        return 0;
    }

    //Defines the size of the grid step for integration
    RenderConfig.GridDelta = RenderConfig.BoxSize/RenderConfig.BoxGridPoints;
    RenderConfig.StepSize = RenderConfig.BoxSize/(RenderConfig.BoxGridPoints*2);

    //Configure output file for VolumeSum metric results
    ofstream csvOutput("VolumeSumOut.csv", std::ios::out);
    if (!csvOutput) {
        printf("Error writing output CSV file!\n");
        return false;
    }
    string stringOut = "Iteration, Volume Sum\n"; //header
    csvOutput.write(stringOut.c_str(), stringOut.size() * sizeof(char));

    clock_t t0, t;
    t0 = clock();

    printf("Allocating CPU Memory...\n");
    //Configure Renderer
    RendererParameters *d_RenderConfig;
    cudaMalloc(&d_RenderConfig, sizeof(RendererParameters));
    cudaMemcpy(d_RenderConfig, &RenderConfig, sizeof(RendererParameters), cudaMemcpyHostToDevice);
    
    // Allocate CPU memory
    float *boxEmission;    
    long long boxArraySize = sizeof(float) * RenderConfig.BoxGridPoints * RenderConfig.BoxGridPoints * RenderConfig.BoxGridPoints;    
    boxEmission = (float*)malloc(boxArraySize);
     

    // Allocate GPU memory
    float *d_boxEmission;   
    cudaMalloc(&d_boxEmission, boxArraySize);
    cudaMemcpy(d_boxEmission, boxEmission, boxArraySize, cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    
    int Integrator_Mode = EmissionOnly; 
    //int Integrator_Mode = EmissionAndRefractionRK4; 
    int *d_Integrator_Mode;
    cudaMalloc(&d_Integrator_Mode, sizeof(int)); 
    cudaMemcpy(d_Integrator_Mode, &Integrator_Mode, sizeof(int), cudaMemcpyHostToDevice);
                
    int Tomography_Algorithm = RenderConfig.TomographyAlgorithm; 
    int *d_Tomography_Algorithm;
    cudaMalloc(&d_Tomography_Algorithm, sizeof(int)); 
    cudaMemcpy(d_Tomography_Algorithm, &Tomography_Algorithm, sizeof(int), cudaMemcpyHostToDevice);

    printf("Raytracer - 3D Texture to GPU - OK\n");

    
    printf("Total Number of Cameras: %d\n", CameraConfigVector.size());

    for (int currentFrame = 0; currentFrame < RenderConfig.NumberOfFrames; currentFrame++){
        //Does a tomographic reconstruction for each frame group.
        printf("========================LOADING CAMERA IMAGES TO MEMORY...============================\n");
        vector <ImageContainer> allViews;
        for (int currentCamera = 0; currentCamera < CameraConfigVector.size(); currentCamera++){
            printf("=============Reading Camera Image %d =============\n", currentCamera);
            //Configure Camera
            CameraParameters CameraConfig; 
            CameraConfig = CameraConfigVector[currentCamera]; //Assigns current camera view to this camera
            InitializeCameraRotationMatrix(CameraConfig);

            //Loads image
            string renderFile = RenderConfig.CameraFileName;
            CameraFileName(renderFile, currentCamera, currentFrame);

            try{
                //Tries to load the image if file exists.
                cimg_library::CImg<double> c_img(renderFile.c_str()); 
                if ((CameraConfig.ImageHeightPixels != c_img.height()) && (CameraConfig.ImageWidthPixels != c_img.width())){
                    //Incorrect size
                    printf("The image size in the configuration file doesn't match the actual image size in the file. Using the actual image size: %d x %d \n", c_img.height(), c_img.width());
                    CameraConfig.ImageHeightPixels = c_img.height();
                    CameraConfig.ImageWidthPixels = c_img.width();                
                } else{
                    printf("Successfully read image: %d x %d \n", c_img.height(), c_img.width());
                }
                //Saves image in memory
                ImageContainer ThisRender;
                ThisRender.Height=CameraConfig.ImageHeightPixels; ThisRender.Width=CameraConfig.ImageWidthPixels;
                ThisRender.Image.reserve(CameraConfig.ImageHeightPixels*CameraConfig.ImageWidthPixels);
                cimg_forXY(c_img,x,y) {ThisRender.Image.push_back(c_img(x,y));}
                allViews.push_back(ThisRender);
            }catch(exception e){
                //Must have failed to locate file or access it.
                printf(e.what());
                printf("\n");
                return 0;
            }
        }   

        string Algo;
        if (Tomography_Algorithm == ART){
            Algo = "ART";
        }else if (Tomography_Algorithm == MART){
            Algo = "MART";
        }
        clock_t tomoClock;
        tomoClock = clock();

        printf("\n\n\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n");
        printf("~~~~~~~~~~~~~~~~~~~~~~~~~INITIALIZING TOMOGRAPHIC RECONSTRUCTION ALGORITHM (%s)~~~~~~~~~~~~~~~~~~~~~~~~~~\n", Algo.c_str());
        printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n");

        //Initialize memory again
        if (Tomography_Algorithm == ART) {
            FillBox(boxEmission, ZEROS, RenderConfig);
        }
        else if (Tomography_Algorithm == MART) {
            FillBox(boxEmission, ONES, RenderConfig);
        }
        // Allocate GPU memoryy
        cudaMemcpy(d_boxEmission, boxEmission, boxArraySize, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        double sumEmission = 0; double prevSumEmission = 0;
        
        dim3 threadsPerBlock(RenderConfig.NumberOfThreadsPerSide, RenderConfig.NumberOfThreadsPerSide);

        dim3 threads3d(RenderConfig.NumberOfThreadsPerSide, RenderConfig.NumberOfThreadsPerSide, RenderConfig.NumberOfThreadsPerSide);
        dim3 numBlocks3d(ceil(RenderConfig.BoxGridPoints / (double) threadsPerBlock.x), ceil(RenderConfig.BoxGridPoints / (double) threadsPerBlock.y), ceil(RenderConfig.BoxGridPoints / (double) threadsPerBlock.z)); 

        for (int Iteration = 0; Iteration<RenderConfig.ReconstructionIterations; Iteration++){
            for (int currentCamera = 0; currentCamera < allViews.size(); currentCamera++) {
                //goes through all cameras and applies the tomographic correction.
                printf("=============Performing %s Correction for Camera %d, Iteration %d =============\n", Algo.c_str(), currentCamera+1, Iteration+1);
                //Configure Camera
                CameraParameters CameraConfig;  CameraParameters *d_CameraConfig;
                CameraConfig = CameraConfigVector[currentCamera]; //Assigns current camera view to this camera
                InitializeCameraRotationMatrix(CameraConfig);

                cudaMalloc(&d_CameraConfig, sizeof(CameraParameters));
                cudaMemcpy(d_CameraConfig, &CameraConfig, sizeof(CameraParameters), cudaMemcpyHostToDevice);

                // Allocate CPU memory
                double *measuredImg; double *d_measuredImg; 
                int arraySize = sizeof(double) * CameraConfig.ImageWidthPixels * CameraConfig.ImageHeightPixels;
                measuredImg = (double*)malloc(arraySize);

                ImageContainer ThisView = allViews[currentCamera];

                for (int xx = 0; xx<CameraConfig.ImageWidthPixels; xx++){
                    for (int yy = 0; yy<CameraConfig.ImageHeightPixels; yy++){
                        measuredImg[(yy * CameraConfig.ImageWidthPixels) + xx] = ThisView.Image[(yy * CameraConfig.ImageWidthPixels) + xx];
                    }
                }
                cudaMalloc(&d_measuredImg, arraySize);
                cudaMemcpy(d_measuredImg, measuredImg, arraySize, cudaMemcpyHostToDevice);
                cudaDeviceSynchronize();
                
                printf("%s Algorithm - Memory CPU to GPU - OK\n", Algo.c_str());
                t0 = clock();
 
                curandState *d_state;
                dim3 numBlocks(ceil(CameraConfig.ImageWidthPixels / (double)threadsPerBlock.x), ceil(CameraConfig.ImageHeightPixels / (double)threadsPerBlock.y));
                cudaMalloc(&d_state, threadsPerBlock.x * threadsPerBlock.y * numBlocks.x * numBlocks.y); //Preallocates slightly more to ensure no memory access error happens.

                initRng<<<numBlocks, threadsPerBlock>>>(d_state, d_RenderConfig); //initializes Random generator
                traceRays_TomoReconstruction<<<numBlocks, threadsPerBlock>>>(d_boxEmission, d_measuredImg, d_RenderConfig, d_CameraConfig, d_state, d_Integrator_Mode, d_Tomography_Algorithm);
                gpuErrchk( cudaPeekAtLastError() );
                gpuErrchk( cudaDeviceSynchronize() );

                //Blurs volume now            
                int blurSize = 1; //plus or minus 1 (i.e., just a little bit of blur)
                int *d_blurSize; cudaMalloc(&d_blurSize, sizeof(int)); cudaMemcpy(d_blurSize, &blurSize, sizeof(int), cudaMemcpyHostToDevice);
                blurVolume<<<numBlocks3d, threads3d>>>(d_boxEmission, d_blurSize, d_RenderConfig); //Blurs the volume to remove high freq. features

                cudaDeviceSynchronize();
                cudaFree(d_CameraConfig); cudaFree(d_measuredImg); cudaFree(d_state); 

                t = clock() - t0;
                double time_memory2 = ((double)t)/CLOCKS_PER_SEC; // in seconds
                printf("%s Algorithm - Raytracing OK - GPU Time: %f s\n",Algo.c_str(), time_memory2);

                //Computes reconstruction sum to evaluate how much the solution is changing            
                double* d_sumEmission; sumEmission = 0;
                cudaMalloc(&d_sumEmission, sizeof(double)); cudaMemcpy(d_sumEmission, &sumEmission, sizeof(double), cudaMemcpyHostToDevice);
                VolumeSum << <numBlocks3d, threads3d >> > (d_boxEmission, d_sumEmission, d_RenderConfig);
                cudaMemcpy(&sumEmission, d_sumEmission, sizeof(double), cudaMemcpyDeviceToHost); cudaFree(d_sumEmission);
                double deltaSum = (sumEmission - prevSumEmission) / sumEmission;
                prevSumEmission = sumEmission;
                printf("Change in volume sum = %f %%\n", deltaSum * 100);

                //Prints out sum value to file
                stringOut = ""; stringOut.append(to_string(Iteration)); stringOut.append(",");
                stringOut.append(to_string(sumEmission)); stringOut.append("\n");
                csvOutput.write(stringOut.c_str(), stringOut.size() * sizeof(char));

            }                  
        }
        //Extracts 3D array from GPU Memory
        cudaMemcpy(boxEmission, d_boxEmission, boxArraySize, cudaMemcpyDeviceToHost); 
        cudaDeviceSynchronize();

        clock_t tomoClockTotal = clock() - tomoClock;
        double timeTomo = ((double)tomoClockTotal) / CLOCKS_PER_SEC; // in seconds
        printf("Tomography - Total Time: %f s\n", timeTomo);

        //Saves 3D file
        printf("=====================Saving 3D file=====================\n");
        string OutFile = RenderConfig.BoxOutputFile;
        OutputFileName(OutFile, currentFrame);
        SaveVTK(OutFile, boxEmission, &RenderConfig);
    }
    

    //Frees memory (Heavy stuff)
    printf("==========================================================\n");
    printf("Done!\n");
    free(boxEmission); cudaFree(d_boxEmission); cudaFree(d_RenderConfig);

    //Closes CSV output
    csvOutput.close();
    
    return 0;
}

