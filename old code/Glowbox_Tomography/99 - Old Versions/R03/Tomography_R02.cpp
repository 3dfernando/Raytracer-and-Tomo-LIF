//==============================================================
//==============================================================
//====================CUDA ART Tomography=======================
//==============================================================
//==============================================================
//Developed by Fernando Zigunov and John Charonko (2023) - Extreme Fluids Group - Los Alamos National Laboratory
//R01: Added CPU code 
//R02: Added rectangular box capability
#pragma once

#include <iostream>
#include <fstream> 
#include <string>
#include <vector>
#include <iterator>
#include <cstdlib>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <random>
#define cimg_display 0 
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

struct double3 {
    double x, y, z;

    double3(double x, double y, double z)
    {
        this->x = x;
        this->y = y;
        this->z = z;
    }
    double3()
    {
        this->x = 0;
        this->y = 0;
        this->z = 0;
    }
};

struct float3 {
    float x, y, z;

    float3(float x, float y, float z)
    {
        this->x = x;
        this->y = y;
        this->z = z;
    }
    float3()
    {
        this->x = 0;
        this->y = 0;
        this->z = 0;
    }
};

struct int3 {
    int x, y, z;

    int3(int x, int y, int z)
    {
        this->x = x;
        this->y = y;
        this->z = z;
    }
    int3()
    {
        this->x = 0;
        this->y = 0;
        this->z = 0;
    }
};

struct Pixel {
    int x;
    int y;
    int cam;
    double Intensity;
};

 struct RendererParameters {
    int NumberOfThreadsPerSide = 8;
    int NumberOfFrames = 1; //Number of tomography frames to analyze
    int RaysTracedPerPixel = 100; 
    int ReconstructionIterations = 1; //Number of reconstruction iterations on the Tomography algorithm
    int TomographyAlgorithm = 0; //Tomography Algorithm Used
    double gammaRelaxationFactor = 0.1; //Relaxation factor for the ART algorithm
    double3 BoxSize = {0.1, 0.1, 0.1}; //Size of the box where 3D data is contained within [m]
    int3 BoxGridPoints = { 128, 128, 128 }; //Number of grid points in the box
    string BoxOutputFile; //Contains the string with the box data file.
    string CameraFileName; //Contains the string with the camera file name structure for the tomography algorithm
    double StepSize; //Step size for integrator
    double3 GridDelta; //Delta value for derivative approximation                
 } ; // Structure to define the parameters of the renderer; initializes to default values

struct CameraParameters {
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
} ; // Structure to define the camera parameters; initializes to default values

struct BoxContents {
    int BoxGridSize = 512; // Number of data points in the box (Box is the same size in all 3 directions)
    vector<float> IOR_Field; //Stores the 3D data with the IOR field in the CPU memory
    vector<float> Emission_Field; //Stores the 3D data with the IOR field in the CPU memory
 } ; // Structure to hold the contents of the 3D box (IOR field and Emission Field)

struct ImageContainer {
    int Height = 0;
    int Width = 0;
    vector<double> Image;
} ; // Structure to hold the images

struct coeffList {
    float coeffs[8];
    long long indices[8];
} ; //List to hold the coefficients of the trilinear interpolation for the ART/MART reconstruction update functions

#pragma endregion

// ====================Helper Functions================ 
#pragma region

double Norm(double3 V){
    //Computes the vector norm
    return sqrt(V.x*V.x+V.y*V.y+V.z*V.z);
}

double3 SubtractVectors(double3 A, double3 B){
    //Computes the vector subtraction A-B    
    return {A.x-B.x, A.y-B.y, A.z-B.z};
}

float RandBetween(float LO, float HI) {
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
                if (words.size()==2){
                    RP.BoxSize = { stod(words[1]), stod(words[1]) , stod(words[1]) };
                    printf("RendererParameters.BoxSize = [%f, %f, %f].\n", RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z);
                }else if (words.size() >= 4) {
                    RP.BoxSize = { stod(words[1]), stod(words[2]) , stod(words[3]) };
                    printf("RendererParameters.BoxSize = [%f, %f, %f].\n", RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z);
                }
                else {
                    printf("Error in line #%d: Argument list contains an incorrect number of arguments (1 argument or 3 arguments required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxGridPoints") == 0){
                printf("Parameter 'RP_BoxGridPoints' identified. \n");
                if (words.size()==2){
                    RP.BoxGridPoints = { stoi(words[1]), stoi(words[1]), stoi(words[1]) };
                    printf("RendererParameters.BoxGridPoints = [%d, %d, %d].\n", RP.BoxGridPoints.x, RP.BoxGridPoints.y, RP.BoxGridPoints.z);
                }else if(words.size() >= 4) {
                    RP.BoxGridPoints = { stoi(words[1]), stoi(words[2]), stoi(words[3]) };
                    printf("RendererParameters.BoxGridPoints = [%d, %d, %d].\n", RP.BoxGridPoints.x, RP.BoxGridPoints.y, RP.BoxGridPoints.z);
                }else{
                    printf("Error in line #%d: Argument list contains an incorrect number of arguments (1 argument or 3 arguments required). \n", lineNumber);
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

    stringOut = "DIMENSIONS "; stringOut.append(to_string(RP->BoxGridPoints.x)); stringOut.append(" ");  //Dimensions of data
    stringOut.append(to_string(RP->BoxGridPoints.y)); stringOut.append(" ");
    stringOut.append(to_string(RP->BoxGridPoints.z)); stringOut.append("\n");
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));

//----Coordinates---
    float Coord;
    float* CoordListX; CoordListX = new float[RP->BoxGridPoints.x];
    float* CoordListY; CoordListY = new float[RP->BoxGridPoints.y];
    float* CoordListZ; CoordListZ = new float[RP->BoxGridPoints.z];
    for(int i=0; i<RP->BoxGridPoints.x; i++){
        Coord = (((float) i + 0.5f) / RP->BoxGridPoints.x - 0.5f) * RP->BoxSize.x;
        //Flips endianness
        CoordListX[i] = ReverseFloat(Coord);
    }
    for (int i = 0; i < RP->BoxGridPoints.y; i++) {
        Coord = (((float)i + 0.5f) / RP->BoxGridPoints.y - 0.5f) * RP->BoxSize.y;
        //Flips endianness
        CoordListY[i] = ReverseFloat(Coord);
    }
    for (int i = 0; i < RP->BoxGridPoints.z; i++) {
        Coord = (((float)i + 0.5f) / RP->BoxGridPoints.z - 0.5f) * RP->BoxSize.z;
        //Flips endianness
        CoordListZ[i] = ReverseFloat(Coord);
    }

    stringOut = "X_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints.x)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordListX, sizeof(float) * RP->BoxGridPoints.x); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character
    
    stringOut = "Y_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints.y)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordListY, sizeof(float) * RP->BoxGridPoints.y); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character
    
    stringOut = "Z_COORDINATES "; stringOut.append(to_string(RP->BoxGridPoints.z)); stringOut.append(" float\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
    fileWrite.write((char*) CoordListZ, sizeof(float) * RP->BoxGridPoints.z); //write the binary data    
    stringOut = "\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); //new line character

    stringOut = "POINT_DATA "; stringOut.append(to_string(RP->BoxGridPoints.x * RP->BoxGridPoints.y * RP->BoxGridPoints.z)); stringOut.append("\n");  
    fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char));
//----Scalar field---
    stringOut = "SCALARS EMISSION float\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); 
    stringOut = "LOOKUP_TABLE default\n"; fileWrite.write(stringOut.c_str(), stringOut.size() * sizeof(char)); 

    //We have to flip endianness of the data prior to writing
    for(int i=0; i<(RP->BoxGridPoints.x * RP->BoxGridPoints.y * RP->BoxGridPoints.z); i++){
        boxEmission[i] = ReverseFloat(boxEmission[i]);
    }
    fileWrite.write((char*) boxEmission, sizeof(float) * RP->BoxGridPoints.x * RP->BoxGridPoints.y * RP->BoxGridPoints.z); //write the binary data for the emission field

    fileWrite.close();
    printf("Successfully saved VTK file!\n");
    return true;
}

void FillBox(float* boxEmission, int BoxContents, RendererParameters RenderConfig) {
    //Fills the 3D box with one of the objects as dictated by BoxContents
    double xLoc, yLoc, zLoc;
    int idxBox;
        //Reference control volumes
        for (int zz = 0; zz < RenderConfig.BoxGridPoints.z; zz++) {
            zLoc = ((((double)zz) / RenderConfig.BoxGridPoints.z) - 0.5) * RenderConfig.BoxSize.z;
            for (int yy = 0; yy < RenderConfig.BoxGridPoints.y; yy++) {
                yLoc = ((((double)yy) / RenderConfig.BoxGridPoints.y) - 0.5) * RenderConfig.BoxSize.y;
                for (int xx = 0; xx < RenderConfig.BoxGridPoints.x; xx++) {
                    xLoc = ((((double)xx) / RenderConfig.BoxGridPoints.x) - 0.5) * RenderConfig.BoxSize.x;
                    idxBox = xx + yy * RenderConfig.BoxGridPoints.x + zz * RenderConfig.BoxGridPoints.x * RenderConfig.BoxGridPoints.y;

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

// ====================Tomography kernels===================
#pragma region

double intersectAABB(double3 origin, double3 dir, double3 boxMin, double3 boxMax) {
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

bool isInsideBox(float3 Coords, RendererParameters *RP){
    //Determines if the coordinates x,y,z are inside the box
    return ((abs(Coords.x)<(RP->BoxSize.x/2)) && (abs(Coords.y)<(RP->BoxSize.y/2)) && (abs(Coords.z)<(RP->BoxSize.z/2)));
}

bool comparePixelBrightness(const Pixel& a, const Pixel& b)
{
    return a.Intensity > b.Intensity;
}

float interpolateTexture_TomoReconstruction(float *boxEmission, float3 normalizedCoord, coeffList &CL, RendererParameters* RP){
    //function returns a similar result to tex3D (trilinear interpolation)
    float xIdx = (RP->BoxGridPoints.x-1) * normalizedCoord.x; float yIdx = (RP->BoxGridPoints.y - 1) * normalizedCoord.y; float zIdx = (RP->BoxGridPoints.z - 1) * normalizedCoord.z; //Uses the boxsize minus one, as 1 represents the end of the box (i.e., the array is from 0 to RP->BoxGridPoints-1)

    float x0 = floor(xIdx); float x1 = x0 + 1;
    float y0 = floor(yIdx); float y1 = y0 + 1;
    float z0 = floor(zIdx); float z1 = z0 + 1;
    float xd, yd, zd;

    x0 = max(0.0f, x0); y0 = max(0.0f, y0); z0 = max(0.0f, z0);
    x1 = min((float)RP->BoxGridPoints.x - 1, x1); y1 = min((float)RP->BoxGridPoints.y - 1, y1); z1 = min((float)RP->BoxGridPoints.z - 1, z1);

    //Inside of bounds, interpolates normally
    if (x0 == x1) {
        xd = 0;
    }else {
        xd = (xIdx - x0) / (x1 - x0);
    }
    if (y0 == y1) {
        yd = 0;
    }
    else {
        yd = (yIdx - y0) / (y1 - y0);
    }
    if (z0 == z1) {
        zd = 0;
    }
    else {
        zd = (zIdx - z0) / (z1 - z0);
    }
        
    //Finds corners of the cube
    long long GPx = (long long) RP->BoxGridPoints.x; //Need to convert everything to long long because the indices will start skipping as floating points
    long long GPy = (long long) RP->BoxGridPoints.y;
    long long GPz = (long long) RP->BoxGridPoints.z;
    long long x0l = (long long)x0; long long x1l = (long long)x1;
    long long y0l = (long long)y0; long long y1l = (long long)y1;
    long long z0l = (long long)z0; long long z1l = (long long)z1;
    CL.indices[0] = (long long)(x0l + y0l * GPx + z0l * GPx * GPy);
    CL.indices[1] = (long long)(x0l + y0l * GPx + z1l * GPx * GPy);
    CL.indices[2] = (long long)(x0l + y1l * GPx + z0l * GPx * GPy);
    CL.indices[3] = (long long)(x0l + y1l * GPx + z1l * GPx * GPy);
    CL.indices[4] = (long long)(x1l + y0l * GPx + z0l * GPx * GPy);
    CL.indices[5] = (long long)(x1l + y0l * GPx + z1l * GPx * GPy);
    CL.indices[6] = (long long)(x1l + y1l * GPx + z0l * GPx * GPy);
    CL.indices[7] = (long long)(x1l + y1l * GPx + z1l * GPx * GPy);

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

void traceRays_TomoReconstruction(float* boxEmission, vector<ImageContainer> allViews, RendererParameters* RP, vector<CameraParameters> CP_Vector, int* IntegratorMode, int* TomographyAlgorithm) {
    
    //Generates a pixel schedule
    vector <Pixel> PixelList;

    for (int cam = 0; cam < CP_Vector.size(); cam++) {
        CameraParameters CP = CP_Vector[cam];
        InitializeCameraRotationMatrix(CP);
        CP_Vector[cam] = CP;
        for (int xp = 0; xp < CP.ImageWidthPixels; xp++) {
            for (int yp = 0; yp < CP.ImageHeightPixels; yp++) {
                Pixel px;
                px.x = xp;
                px.y = yp; 
                px.cam = cam;
                px.Intensity = (float) allViews[cam].Image[(yp * CP.ImageWidthPixels) + xp];
                PixelList.push_back(px);
            }
        }
    }

    //Sorts the list by brightness
    std::sort(PixelList.begin(), PixelList.end(), comparePixelBrightness);

    ////Shuffles the list
    //auto rng = std::default_random_engine{};
    //std::shuffle(std::begin(PixelList), std::end(PixelList), rng);


    #pragma omp parallel
    {
        long sz = PixelList.size();
        int num_threads = omp_get_max_threads();
        #pragma omp for schedule(static, num_threads) 
        for (int PixelIndex = 0; PixelIndex < PixelList.size(); PixelIndex++) {
        //for (int PixelIndex = 0; PixelIndex < 1000000; PixelIndex++) {
            //Goes through each pixel for the tomography reconstruction algorithm
            float pixelIntensity = PixelList[PixelIndex].Intensity;
            int xPixel = PixelList[PixelIndex].x;
            int yPixel = PixelList[PixelIndex].y;
            int camera = PixelList[PixelIndex].cam;

            if (PixelIndex % 100000 == 0) {
                float pixelPct = 100*PixelIndex / PixelList.size();
                printf("Projecting Pixel %d/%d (%0.2f %%)... [x,y]=[%d,%d], cam=%d, I=%f \n", PixelIndex, PixelList.size(), pixelPct, xPixel, yPixel, camera, pixelIntensity);
            }

            CameraParameters CP = CP_Vector[camera];

            double intersectionDistance;
            double3 ray_rot;
            double3 rayDir_rot;
            double rayPhi1, rayTheta1; //Ray angles for transfer matrix, at the sensor
            double rayx2, rayPhi2, rayy2, rayTheta2; //Ray angles for transfer matrix, at the lens (sensor side)
            double rayx3, rayPhi3, rayy3, rayTheta3; //Ray angles for transfer matrix, at the lens (image side)

            double rayx1 = ((((double)xPixel + 0.5) / (CP.ImageWidthPixels)) - 0.5) * (CP.sensorWidth); //Adds 0.5 to the pixel (x,y) indices to consider the physical center of the pixel
            double rayy1 = ((((double)yPixel + 0.5) / (CP.ImageHeightPixels)) - 0.5) * (CP.sensorHeight);

            rayx2 = 0; //Ray positions at the lens
            rayy2 = 0;
            rayPhi1 = (rayx2 - rayx1) / (CP.lensZlocation); //Ray angles at the sensor
            rayTheta1 = (rayy2 - rayy1) / (CP.lensZlocation);
            rayPhi2 = rayPhi1; rayTheta2 = rayTheta1; //Ray angles at the lens (sensor side)    

            //Thin lens transfer matrix
            rayx3 = rayx2; //Ray positions at the lens
            rayy3 = rayy2;
            rayPhi3 = rayPhi2 - rayx2 / (CP.lensFocalLength); //Ray angles at the lens (image side)
            rayTheta3 = rayTheta2 - rayy2 / (CP.lensFocalLength);

            //Now we know the ray angles in the camera axis reference frame, we need to translate to the world coordinate system.
            ray_rot.x = -(CP.cameraRotationMatrix[0][0] * rayx3 + CP.cameraRotationMatrix[0][1] * rayy3 + CP.cameraRotationMatrix[0][2] * CP.lensZlocation) + CP.cameraSensorPosition.x;
            ray_rot.y = -(CP.cameraRotationMatrix[1][0] * rayx3 + CP.cameraRotationMatrix[1][1] * rayy3 + CP.cameraRotationMatrix[1][2] * CP.lensZlocation) + CP.cameraSensorPosition.y;
            ray_rot.z = -(CP.cameraRotationMatrix[2][0] * rayx3 + CP.cameraRotationMatrix[2][1] * rayy3 + CP.cameraRotationMatrix[2][2] * CP.lensZlocation) + CP.cameraSensorPosition.z;

            rayDir_rot.x = -(CP.cameraRotationMatrix[0][0] * rayPhi3 + CP.cameraRotationMatrix[0][1] * rayTheta3 + CP.cameraRotationMatrix[0][2]);
            rayDir_rot.y = -(CP.cameraRotationMatrix[1][0] * rayPhi3 + CP.cameraRotationMatrix[1][1] * rayTheta3 + CP.cameraRotationMatrix[1][2]);
            rayDir_rot.z = -(CP.cameraRotationMatrix[2][0] * rayPhi3 + CP.cameraRotationMatrix[2][1] * rayTheta3 + CP.cameraRotationMatrix[2][2]);

            //Normalizes the ray direction vector
            double DirLength = Norm(rayDir_rot);
            rayDir_rot.x = rayDir_rot.x / DirLength;
            rayDir_rot.y = rayDir_rot.y / DirLength;
            rayDir_rot.z = rayDir_rot.z / DirLength;

            double3 BoxMin = { -RP->BoxSize.x / 2, -RP->BoxSize.y / 2, -RP->BoxSize.z / 2 }; double3 BoxMax = { RP->BoxSize.x / 2, RP->BoxSize.y / 2, RP->BoxSize.z / 2 };
            intersectionDistance = intersectAABB(ray_rot, rayDir_rot, BoxMin, BoxMax);

            float IntensityIntegrator = 0.0f;
            float Norm2_Coefficients = 0.0f;
            float Max_Coefficient = 0.0f;
            coeffList CL;

            for (int round = 0; round < 2; round++) {
                if (intersectionDistance > 0) {
                    float3 rayPosition_R, rayDirection_T;
                    //Gets the origin of the ray from the box intersection.
                    //Initializes the integrator
                    rayPosition_R.x = ray_rot.x + intersectionDistance * rayDir_rot.x;
                    rayPosition_R.y = ray_rot.y + intersectionDistance * rayDir_rot.y;
                    rayPosition_R.z = ray_rot.z + intersectionDistance * rayDir_rot.z;

                    rayDirection_T.x = rayDir_rot.x; //Assumes IOR outside box is 1, so T_x=n*cos(alpha) is just T_x=cos(alpha)
                    rayDirection_T.y = rayDir_rot.y;
                    rayDirection_T.z = rayDir_rot.z;

                    //Finds all voxels that could intercept this pixel
                    float emission_val;
                    do {

                        float3 normalizedCenterCoord;
                        normalizedCenterCoord = { (float)(rayPosition_R.x / RP->BoxSize.x + 0.5), (float)(rayPosition_R.y / RP->BoxSize.y + 0.5), (float)(rayPosition_R.z / RP->BoxSize.z + 0.5) };
                        emission_val = interpolateTexture_TomoReconstruction(boxEmission, normalizedCenterCoord, CL, RP);

                        if (round == RAYTRACE) {
                            //Increments emission integrator
                            IntensityIntegrator += ((double)emission_val);
                            //Increments the coefficient norm
                            int ii = 0;
                            while (ii < 8) {
                                Norm2_Coefficients += CL.coeffs[ii] * CL.coeffs[ii];
                                //Updates the value of the maximum coefficient
                                Max_Coefficient = max(Max_Coefficient, CL.coeffs[ii]);
                                ii++;
                            }
                        }
                        else if (round == UPDATEVOXELS) {
                            //Computes projection error
                            if (*TomographyAlgorithm == ART) {
                                //float pixelIntensity = (float) allViews[camera].Image[(yPixel * CP.ImageWidthPixels) + xPixel];
                                float errorProjection = pixelIntensity / 256.0f - IntensityIntegrator; //Projection error (p_i-A*g)

                                //Performs the correction of the voxels in the emission field
                                int ii = 0;
                                while (ii < 8) {
                                    float correction = (errorProjection * CL.coeffs[ii] / ((float)Norm2_Coefficients)) * ((float)RP->gammaRelaxationFactor);

                                    boxEmission[CL.indices[ii]] += correction;
                                    if (boxEmission[CL.indices[ii]] < 0.0f) {
                                        boxEmission[CL.indices[ii]] = 0.0f; //only allows positive emission
                                    }
                                    ii++;
                                }
                            }
                            else if (*TomographyAlgorithm == MART) {
                                //Uses the MART update function
                                if (Max_Coefficient > 0) { //Only updates voxels if there are any voxels that cross the pixel considered
                                    //float pixelIntensity = (float)allViews[camera].Image[(yPixel * CP.ImageWidthPixels) + xPixel];
                                    float errorProjection = pixelIntensity / (IntensityIntegrator * 256.0f); //Projection error ratio (p_i/A*g)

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
                                            boxEmission[CL.indices[ii]] *= correction;
                                        }

                                        if (isinf(boxEmission[CL.indices[ii]]) || isnan(boxEmission[CL.indices[ii]])) {
                                            boxEmission[CL.indices[ii]] = 1.0f;
                                        }

                                        ii++;
                                    }
                                }
                            }
                        }
                        //Advances the ray into the box
                        rayPosition_R.x = rayPosition_R.x + rayDirection_T.x * RP->StepSize;
                        rayPosition_R.y = rayPosition_R.y + rayDirection_T.y * RP->StepSize;
                        rayPosition_R.z = rayPosition_R.z + rayDirection_T.z * RP->StepSize;

                    } while (isInsideBox(rayPosition_R, RP));

                    //Goes through the voxel list and updates the box

                }
            }            
        }
    }

    return;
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
    RenderConfig.GridDelta.x = RenderConfig.BoxSize.x/RenderConfig.BoxGridPoints.x;
    RenderConfig.GridDelta.y = RenderConfig.BoxSize.y / RenderConfig.BoxGridPoints.y;
    RenderConfig.GridDelta.z = RenderConfig.BoxSize.z / RenderConfig.BoxGridPoints.z;
    RenderConfig.StepSize = min(min(RenderConfig.BoxSize.x/ (RenderConfig.BoxGridPoints.x*2), RenderConfig.BoxSize.y / (RenderConfig.BoxGridPoints.y * 2)), RenderConfig.BoxSize.z / (RenderConfig.BoxGridPoints.z * 2));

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
    
    // Allocate CPU memory 
    long long boxArraySize = sizeof(float) * (long long) RenderConfig.BoxGridPoints.x * (long long)RenderConfig.BoxGridPoints.y * (long long)RenderConfig.BoxGridPoints.z;
    float* boxEmission = new float[boxArraySize];     

    int Integrator_Mode = EmissionOnly; 
    //int Integrator_Mode = EmissionAndRefractionRK4;     
                
    int Tomography_Algorithm = RenderConfig.TomographyAlgorithm; 
    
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
        

        for (int Iteration = 0; Iteration<RenderConfig.ReconstructionIterations; Iteration++){

            printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~%s ITERATION %d~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n", Algo.c_str(), Iteration+1);
            t0 = clock();
            traceRays_TomoReconstruction(boxEmission, allViews, &RenderConfig, CameraConfigVector, &Integrator_Mode, &Tomography_Algorithm);
            t = clock() - t0;
            double time_memory2 = ((double)t) / CLOCKS_PER_SEC; // in seconds
            printf("%s Algorithm - Raytracing OK - Time: %f s\n", Algo.c_str(), time_memory2);
              
        }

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
    
    //Closes CSV output
    csvOutput.close();
    
    return 0;
}

