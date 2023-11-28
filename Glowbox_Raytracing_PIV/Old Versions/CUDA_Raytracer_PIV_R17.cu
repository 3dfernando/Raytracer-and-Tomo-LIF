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
//R11, R12 - Implemented VTK file reader to read in 3D array with data. The function ReadVTK reads in a very specific data format (rectilinear grid) that is by with a Matlab code (Convert_Density_HDF5_VTK.m)
//R14 - Changed the file format of the RP_BoxDataFile variable to include the full path;
//R15 - Added possibility of rendering multiple IOR scales to save setup time
//R16 - Added rectangular boxes to renderer
//R17 - Added capability to render multiple volume files in a batch by using a file naming convention (say, 'Field<frame>.vtk' -> 'Field0.vtk')

//Compile with:
//nvcc CUDA_Raytracer_PIV_R17.cu -std=c++17 -o CUDA_Raytracer_PIV_R17

#include <iostream>
#include <filesystem>
#include <regex>
#include <fstream> 
#include <string>
#include <vector>
#include <iterator>
#include <cstdlib>
#include <curand.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <sstream>
#include <iomanip>
#define cimg_display 0        // No need for X11 stuff
#include "CImg.h"

using namespace cimg_library;
using namespace std;
using namespace std::filesystem;

#define PI 3.141592653589793

#define EmissionOnly 0 //Flag to indicate the TraceRays integrator to simulate only emission
#define EmissionAndRefractionRK4 1 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients
#define EmissionAndRefractionEuler 2 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients

#define THINLENS 0 //For modeling the lens
#define THICKLENS 1

#define MaxCameras 256 //Maximum number of cameras possible in the file (256 is already egregious!!)

texture<float, 3> IORtexture;
cudaArray* d_boxIOR = NULL;

// ====================Structure Definitions================ 
//****note: all units are assumed to be in meters****
#pragma region
typedef struct {
                int NumberOfThreadsPerSide = 128;
                int RaysTracedPerPixel = 100; 
                double3 BoxSize = {0.1, 0.1, 0.1}; //Size of the box where 3D data is contained within [m]
                string BoxDataFile; //Contains the string with the box data file.
                string ParticleFile; //Contains the string with the particle files.
                double StepSize; //Step size for integrator
                double3 GridDelta; //Delta value for derivative approximation
                float IOR_Scale = 0; //Stores the current IOR scale when rendering the IOR field
                int nParticles = 0; //Stores the particle count for the current set
                int LensModel = THINLENS; //For modeling the lens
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
                int3 BoxGridSize = {512, 512, 512}; // Number of data points in the box (Box is the same size in all 3 directions)
                long long totalBoxElements = 0; //Total number of elements in the box.
                float* IOR_Field; //Stores the 3D data with the IOR field in the CPU memory
                float3* Particles; //Stores the Particles
                int nParticles; //number of particles
               } BoxContents; // Structure to hold the contents of the 3D box (IOR field and Emission Field)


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

void eraseSubStr(std::string & mainStr, const std::string & toErase)
{
    //https://thispointer.com/how-to-remove-substrings-from-a-string-in-c/
    // Search for the substring in string
    size_t pos = mainStr.find(toErase);
    if (pos != std::string::npos)
    {
        // If found then erase it from string
        mainStr.erase(pos, toErase.length());
    }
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

bool ReadVTK_IOR(string fileName, BoxContents& VTK_Contents){
    //This function will read a VTK file produced by vtkwrite in Matlab. This one reads the IOR field
    //Limitations: 
    //[1] Uses vtk v2.0 and only supports box-like input data with the same number of grid points in the X, Y and Z directions.  
    //[2] There must be a scalar field inside the VTK named IOR. If IOR is not to be simulated, fill IOR with ones and make RP_IORScale=0
    //[3] Only supports the BINARY file format
    //[4] Only supports RECTILINEAR_GRID as the dataset format
    //[5] Binary data is big-endian (that's how Matlab saves with fwrite)

    //Expected format follows https://kitware.github.io/vtk-examples/site/VTKFileFormats/ (Accessed in Jan 2023)
    //# vtk Datafile Version 2.0
    //BINARY
    //DATASET RECTILINEAR_GRID
    //DIMENSIONS xx yy zz (should be the same, xx=yy=zz)
    //X_COORDINATES xx float
    //#&$^%(@*&%@)(#%*&@#_)(*%&@#_#@*%&@#_%& (i.e., binary data for X_COORDINATES)
    //Y_COORDINATES yy float
    //#&$^%(@*&%@)(#%*&@#_)(*%&@#_#@*%&@#_%& (i.e., binary data for Y_COORDINATES)
    //Z_COORDINATES zz float
    //#&$^%(@*&%@)(#%*&@#_)(*%&@#_#@*%&@#_%& (i.e., binary data for Z_COORDINATES)
    //POINT_DATA xx*yy*zz
    //SCALARS IOR float
    //LOOKUP_TABLE default
    //#&$^%(@*&%@)(#%*&@#_)(*%&@#_#@*%&@#_%& (i.e., binary data for IOR)
    
    ifstream fileRead(fileName, std::ios::binary);
    if (!fileRead) {
        printf("Unable to open box data file!\n");
        return false;
    }

    string currentLine;

    //Line 1: File header
    printf("Reading Box File %s: Line [1]... (VTK header)\n", fileName.c_str());
    getline(fileRead, currentLine);
    vector<string> words = split(currentLine, ' '); //Splits string into its "words"
    bool isVTK = false;
    for (int i=0; i<words.size(); i++){
        /*if ((words[i].compare("vtk") == 0)){
            isVTK = true;
        }*/
        if (iequals(words[i], "vtk")){
            isVTK = true;
        }
    }
    if (!isVTK){
        printf("Incompatible file header! Header must contain the word 'vtk'.");
        return false;
    }
    printf("Compatible header VTK found.\n");

    //Line 2: File description (irrelevant)
    printf("Reading Box File %s: Line [2]... (File Description)\n", fileName.c_str()); getline(fileRead, currentLine);

    //Line 3: Binary/ASCII
    printf("Reading Box File %s: Line [3]... (Binary flag)\n", fileName.c_str());
    getline(fileRead, currentLine);
    if (!iequals(currentLine, "binary")){
        printf("Binary flag is not set! Line [3] should have the text 'BINARY' in it.");
        return false;
    }
    printf("Compatible BINARY flag found.\n");

    //Line 4: Rectilinear grid flag
    printf("Reading Box File %s: Line [4]... (Rectilinear grid flag)\n", fileName.c_str());
    getline(fileRead, currentLine);
    words = split(currentLine, ' '); //Splits string into its "words"
    if (!(iequals(words[0], "dataset") && iequals(words[1], "rectilinear_grid"))){
        printf("Rectilinear flag is not set! Line [4] should have the text 'DATASET RECTILINEAR_GRID' in it.");
        return false;
    }
    printf("Compatible RECTILINEAR_GRID flag found.\n");

    //Line 5: Data dimensions
    printf("Reading Box File %s: Line [5]... (Data dimensions)\n", fileName.c_str());
    getline(fileRead, currentLine);
    words = split(currentLine, ' '); //Splits string into its "words"
    if (!iequals(words[0], "dimensions")){
        printf("Line [5] should begin with the text 'DIMENSIONS'.");
        return false;
    }
    int xDim; int yDim; int zDim;
    if (words.size() >= 4) {
        xDim = stoi(words[1]); yDim = stoi(words[2]); zDim = stoi(words[3]);
    }
    else {
        printf("Line [5] needs at least 3 arguments (e.g.:'DIMENSIONS 64 64 64').");
        return false;
    }
    VTK_Contents.BoxGridSize.x = xDim;
    VTK_Contents.BoxGridSize.y = yDim;
    VTK_Contents.BoxGridSize.z = zDim;
    printf("Grid dimensions are correctly identified: %d x %d x %d.\n", xDim, yDim, zDim);
    VTK_Contents.totalBoxElements = xDim * yDim * zDim;

    //Preallocates memory for 3D arrays
    VTK_Contents.IOR_Field = (float*) malloc(VTK_Contents.totalBoxElements * sizeof(float));

    //Finds the string SCALARS:
    float Progress;

    while (1) {
        printf("Reading Box File %s: Finding string 'SCALARS'...\n", fileName.c_str());
        
        bool stringFound = false;
        string currentWord="";
        char currentChar;
        while (!(stringFound || fileRead.eof())){
            fileRead.get(currentChar);
            //printf("New Character: %c; ", currentChar);

            currentWord.push_back(currentChar);
            if(currentWord.size()>7){
                //Only looks at the last 7 characters to try and form the string SCALARS
                currentWord = currentWord.substr(1, currentWord.size() - 1);
            }

            //printf("Current String: %s; \n", currentWord);        
            if(iequals(currentWord, "scalars")){
                //Found it!
                stringFound = true;
                int A = fileRead.tellg();
                printf("Found string 'SCALARS' at position: %i; ", A);
            }
        }
        if (fileRead.eof()){
            //SCALARS is not in the file!
            printf("Error. The word 'SCALARS' is not present in the file, so the contents of the box can't be read.\n");
            return false;
        }

        string currentScalarField = ""; 
        bool foundSpace=false; string currentShar;
        fileRead.get(currentChar);
        while(!foundSpace){
            fileRead.get(currentChar);
            currentShar = currentChar;
            
            if(iequals(currentShar," ")){
                foundSpace = true;
            }else{
                currentScalarField.push_back(currentChar);
            }
        }
        printf("Scalar field name: '%s'\n", currentWord.c_str());

        if (iequals(currentScalarField, "ior")){
            printf("Field correctly identified as a valid field.\n");
                printf("Populating %s field now...\n", currentScalarField);
            getline(fileRead,currentLine); //finishes reading the current line (data type is always float)
            getline(fileRead,currentLine); //reads line 'LOOKUP_TABLE default' (nothing to do here)

            //Now we will read actual data. Includes a for loop for this one.        
            long long idx=0;
            float currentVal; char currentCharVal_BigEndian[4]; //float is 4 chars long
            char currentCharVal_LittleEndian[4];
            if(iequals(currentScalarField, "ior")){
                for (int zz=0; zz<xDim; zz++){
                    for (int yy=0; yy<xDim; yy++){
                        for (int xx=0; xx<xDim; xx++){
                            idx = xx + xDim * (yy + yDim * (zz));

                            fileRead.read(currentCharVal_BigEndian, 4); //Reads the file. It is generated as a big-endian 4-byte float
                            for (int ii=0; ii<4; ii++){
                                currentCharVal_LittleEndian[3-ii]=currentCharVal_BigEndian[ii]; //converts to Little-endian
                            }
                            memcpy(&currentVal, &currentCharVal_LittleEndian[0], sizeof(currentVal));
                            //printf("%d->%f;", idx, currentVal);

                            VTK_Contents.IOR_Field[idx]=currentVal; //This function scales the IOR field (between 0 and 1) to an actual IOR field (between 1 and 1+IORScale)
                        }
                    }
                    Progress = (((float) VTK_Contents.totalBoxElements) + (float) idx) / ((float) VTK_Contents.totalBoxElements);
                    printf("\33[2K\r Loading IOR Field... Progress %.2f %%", Progress*100.0);
                    fflush(stdout);
                }
            }

        }else{
            printf("This scalar field name (%s) was not recognized. Valid field name is only 'IOR'.\n", currentScalarField);
        }
    }   

    fileRead.close();
    return true;
}

bool ReadVTK_Particles(string fileName, BoxContents *VTK_Contents) {
    //Reads the particles in a field declared within the VTK
    //This function will read a VTK file produced by vtkwrite in Matlab. This one reads the particles in the box.
    //Limitations: 
    //[1] Uses vtk v2.0 and only supports a FIELD.  
    //[2] There must be a DATASET FIELD inside the VTK named PARTICLES. 
    //[3] Only supports the BINARY file format
    //[4] Binary data is big-endian (that's how Matlab saves with fwrite)

    //Expected format follows https://kitware.github.io/vtk-examples/site/VTKFileFormats/ (Accessed in Jan 2023)
    //# vtk Datafile Version 2.0
    //BINARY
    //DATASET FIELD
    //FIELD PARTICLES 1
    //PIV 3 NNN float  (a matrix 3 x NNN is defined inside the dataset)
    //#&$^%(@*&%@)(#%*&@#_)(*%&@#_#@*%&@#_%& (i.e., binary data for particles)
    
    ifstream fileRead(fileName, std::ios::binary);
    if (!fileRead) {
        printf("Unable to open box data file!\n");
        return false;
    }

    string currentLine;

    //Line 1: File header
    printf("Reading Box File %s: Line [1]... (VTK header)\n", fileName.c_str());
    getline(fileRead, currentLine);
    vector<string> words = split(currentLine, ' '); //Splits string into its "words"
    bool isVTK = false;
    for (int i=0; i<words.size(); i++){
        /*if ((words[i].compare("vtk") == 0)){
            isVTK = true;
        }*/
        if (iequals(words[i], "vtk")){
            isVTK = true;
        }
    }
    if (!isVTK){
        printf("Incompatible file header! Header must contain the word 'vtk'.");
        return false;
    }
    printf("Compatible header VTK found.\n");

    //Line 2: File description (irrelevant)
    printf("Reading Box File %s: Line [2]... (File Description)\n", fileName.c_str()); getline(fileRead, currentLine);

    //Line 3: Binary/ASCII
    printf("Reading Box File %s: Line [3]... (Binary flag)\n", fileName.c_str());
    getline(fileRead, currentLine);
    if (!iequals(currentLine, "binary")){
        printf("Binary flag is not set! Line [3] should have the text 'BINARY' in it.");
        return false;
    }
    printf("Compatible BINARY flag found.\n");

    //Line 4: Rectilinear grid flag
    printf("Reading Box File %s: Line [4]... (Field flag)\n", fileName.c_str());
    getline(fileRead, currentLine);
    words = split(currentLine, ' '); //Splits string into its "words"
    if (!(iequals(words[0], "dataset") && iequals(words[1], "field"))){
        printf("Field flag is not set! Line [4] should have the text 'DATASET FIELD' in it.");
        return false;
    }
    printf("Compatible DATASET FIELD flag found.\n");

    //Line 5: Field Particles flag
    printf("Reading Box File %s: Line [5]... (Field Particles)\n", fileName.c_str());
    getline(fileRead, currentLine);
    words = split(currentLine, ' '); //Splits string into its "words"
    if (!(iequals(words[0], "field") && iequals(words[1], "particles"))){
        printf("Field particles is not set! Line [5] should have the text 'FIELD PARTICLES 1' in it.");
        return false;
    }
    printf("Compatible FIELD PARTICLES 1 found.\n");

    //Line 6: Data dimensions
    printf("Reading Box File %s: Line [6]... (Data dimensions)\n", fileName.c_str());
    getline(fileRead, currentLine);
    words = split(currentLine, ' '); //Splits string into its "words"
    int nDim;
    if (words.size() >= 3) {
        nDim = stoi(words[1]); 
        VTK_Contents->nParticles = stoi(words[2]);
    }
    else {
        printf("Line [6] needs at least 2 arguments (e.g.:'PIV_PARTICLES 3 10000' for 10000 particles with 3 dimensions xyz each).");
        return false;
    }

    //Preallocates memory for particle field
    VTK_Contents->Particles = (float3*) malloc(VTK_Contents->nParticles * sizeof(float3));

    //Now we will read actual data. Includes a for loop for this one.   
    float currentVal; char currentCharVal_BigEndian[4]; //float is 4 chars long
    char currentCharVal_LittleEndian[4];
    float Progress; float3 ThisParticle;
    printf("~~~~~~~~~~~~~~~~~~~\n~~~~~~~~~~~~~~~~~~~\n~~~~~~~~~~~~~~~~~~~\n");
    for (int pp=0; pp<VTK_Contents->nParticles; pp++){
        for (int coord=0; coord<3; coord++){

            fileRead.read(currentCharVal_BigEndian, 4); //Reads the file. It is generated as a big-endian 4-byte float
            for (int ii=0; ii<4; ii++){
                currentCharVal_LittleEndian[3-ii]=currentCharVal_BigEndian[ii]; //converts to Little-endian
            }
            memcpy(&currentVal, &currentCharVal_LittleEndian[0], sizeof(currentVal));

            if (coord == 0){
                ThisParticle.x=currentVal; 
            }
            else if(coord == 1){
                ThisParticle.y=currentVal; 
            }
            else if(coord == 2){
                ThisParticle.z=currentVal; 
            }
            VTK_Contents->Particles[pp]=ThisParticle;
        }
        //printf("[%e, %e, %e]", VTK_Contents->Particles[pp].x, VTK_Contents->Particles[pp].y, VTK_Contents->Particles[pp].z);

        if ((VTK_Contents->nParticles > 100) && ((pp % (VTK_Contents->nParticles/50)) == 0)){
            Progress = (float) pp / (float) VTK_Contents->nParticles;
            printf("\33[2K\r Loading Particles... Progress %.2f %%", Progress*100.0);
            fflush(stdout);
        }
    }    

    fileRead.close();
    return true;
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
                if (words.size()==2){
                    RP.BoxSize = {stod(words[1]), stod(words[1]), stod(words[1])};
                    printf("RendererParameters.BoxSize = [%f, %f, %f].\n", RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z);
                }else if(words.size()==4){
                    RP.BoxSize = {stod(words[1]), stod(words[2]), stod(words[3])};
                    printf("RendererParameters.BoxSize = [%f, %f, %f].\n", RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z);
                }else{
                    printf("Error in line #%d: Either provide 1 argument for cube box or 3 for rectangular box. \n", lineNumber);
                }
            }else if (words[0].compare("RP_BoxDataFile") == 0){
                printf("Parameter 'RP_BoxDataFile' identified. \n");
                if (words.size()>=2){
                    //Defines the box data file as the entire content of this line to account for potential spaces in the file path
                    printf(currentLine.substr(15, currentLine.length() - 15).c_str());
                    RP.BoxDataFile = currentLine.substr(15, currentLine.length() - 15);
                    printf("RendererParameters.RP_BoxDataFile = %s.\n", RP.BoxDataFile.c_str());
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }
            else if (words[0].compare("RP_ParticleFile") == 0) {
                printf("Parameter 'RP_ParticleFile' identified. \n");
                if (words.size() >= 2) {
                    //Defines the box data file as the entire content of this line to account for potential spaces in the file path
                    printf(currentLine.substr(16, currentLine.length() - 16).c_str());
                    RP.ParticleFile = currentLine.substr(16, currentLine.length() - 16);
                    printf("RendererParameters.RP_ParticleFile = %s.\n", RP.BoxDataFile.c_str());
                }
                else {
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }
            else if (words[0].compare("RP_IORScale") == 0){
                printf("Parameter 'RP_IORScale' identified. \n");
                if (words.size()>=2){
                    RP.IOR_Scale = stof(words[1]);
                    printf("RendererParameters.RP_IORScale = %f.\n", RP.IOR_Scale);
                }else{
                    printf("Error in line #%d: Not enough arguments (at least 1 argument required). \n", lineNumber);
                }
            }
            else if (words[0].compare("RP_LensModel") == 0){
                printf("Parameter 'RP_LensModel' identified. \n");
                if (words.size()>=2){
                    if (iequals(words[1],"thin")){
                        RP.LensModel = THINLENS;
                    printf("RendererParameters.RP_LensModel = THINLENS.\n");
                    }else{
                        RP.LensModel = THICKLENS;
                    printf("RendererParameters.RP_LensModel = THICKLENS.\n");
                    }
                }else{
                    printf("Error in line #%d: Not enough arguments (at least 1 argument required). \n", lineNumber);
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

bool replace(std::string& str, const std::string& from, const std::string& to) {
    //https://stackoverflow.com/questions/3418231/replace-part-of-a-string-with-another-string
    size_t start_pos = str.find(from);
    if(start_pos == std::string::npos)
        return false;
    str.replace(start_pos, from.length(), to);
    return true;
}

void VTK_FileName(string &GenericString, int CameraIndex, int FrameIndex){
    //Converts the generic input string (i.e., Field<Frame>.vtk) into a numbered string (i.e., Field0.vtk)
    replace(GenericString, "<Frame>", to_string(FrameIndex));    
    replace(GenericString, "<frame>", to_string(FrameIndex));  
    return; 
}
#pragma endregion

// ====================GPU CUDA Function Kernels================
#pragma region  
__device__ float dotVectors(float3 A, float3 B){
    //Returns the dot product A.B
    return (A.x * B.x + A.y * B.y + A.z * B.z);
}

__device__ float3 subtractVectors(float3 A, float3 B){
    //Returns the dot product A.B
    return {A.x - B.x, A.y - B.y, A.z - B.z};
}

__device__ float3 addVectors(float3 A, float3 B){
    //Returns the dot product A.B
    return {A.x + B.x, A.y + B.y, A.z + B.z};
}

__device__ float vectorNorm(float3 A){
    return sqrt(A.x * A.x + A.y * A.y + A.z * A.z);
}

__device__ float3 vectorScalarMul(float3 A, float B){
    return {A.x * B, A.y * B, A.z * B, };
}

__device__ float3 unitVector(float3 A){
    //Returns the unit vector for A
    float n = vectorNorm(A);
    return vectorScalarMul(A, 1.0/n);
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
    return ((abs(Coords.x)<(RP->BoxSize.x/2)) && (abs(Coords.y)<(RP->BoxSize.y/2)) && (abs(Coords.z)<(RP->BoxSize.z/2)));
}

__global__ void initRng(curandState *state, RendererParameters *RP) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    curand_init(1250, idx, 0, &state[idx]);
}

__device__ float3 compute_Dfn_nGradn(float3 Coords, RendererParameters *RP){
    // This function will compute the D function in Sharma's paper. (i.e., n*grad(n))
    float3 normalizedCoord_Center;
    float3 normalizedCoord_Up;
    float3 normalizedCoord_Dn;
    float ior_val;
    float3 ior_grad, Dfn;

    normalizedCoord_Center.x = Coords.x/RP->BoxSize.x + 0.5f; normalizedCoord_Center.y = Coords.y/RP->BoxSize.y + 0.5f; normalizedCoord_Center.z = Coords.z/RP->BoxSize.z + 0.5f;
    normalizedCoord_Up.x = (Coords.x+RP->GridDelta.x)/RP->BoxSize.x + 0.5f; normalizedCoord_Up.y = (Coords.y+RP->GridDelta.y)/RP->BoxSize.y + 0.5f; normalizedCoord_Up.z = (Coords.z+RP->GridDelta.z)/RP->BoxSize.z + 0.5f;
    normalizedCoord_Dn.x = (Coords.x-RP->GridDelta.x)/RP->BoxSize.x + 0.5f; normalizedCoord_Dn.y = (Coords.y-RP->GridDelta.y)/RP->BoxSize.y + 0.5f; normalizedCoord_Dn.z = (Coords.z-RP->GridDelta.z)/RP->BoxSize.z + 0.5f;

    ior_val = 1 + RP->IOR_Scale * tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Center.z);
    ior_grad.x = RP->IOR_Scale * ((tex3D(IORtexture, normalizedCoord_Up.x, normalizedCoord_Center.y, normalizedCoord_Center.z) - tex3D(IORtexture, normalizedCoord_Dn.x, normalizedCoord_Center.y, normalizedCoord_Center.z)) / (2*RP->GridDelta.x));
    ior_grad.y = RP->IOR_Scale * ((tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Up.y, normalizedCoord_Center.z) - tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Dn.y, normalizedCoord_Center.z)) / (2*RP->GridDelta.y));
    ior_grad.z = RP->IOR_Scale * ((tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Up.z) - tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Dn.z)) / (2*RP->GridDelta.z));
    
    Dfn.x = ior_val * ior_grad.x;
    Dfn.y = ior_val * ior_grad.y;
    Dfn.z = ior_val * ior_grad.z;

    return Dfn;    
}

__device__ float compute_n(float3 Coords, RendererParameters *RP){
    // This function will compute n (the index of refraction) at the cell.
    float3 normalizedCoord_Center;
    float ior_val;

    normalizedCoord_Center.x = Coords.x/RP->BoxSize.x + 0.5f; normalizedCoord_Center.y = Coords.y/RP->BoxSize.y + 0.5f; normalizedCoord_Center.z = Coords.z/RP->BoxSize.z + 0.5f;
 
    ior_val = 1 + RP->IOR_Scale * tex3D(IORtexture, normalizedCoord_Center.x, normalizedCoord_Center.y, normalizedCoord_Center.z);
    
    return ior_val;    
}

__device__ float3 CameraToWorld(float3 CameraCoords, CameraParameters *CP){
    //Applies the camera rotation matrix to rotate a coordinate in the camera coord. system to the world coord. system  
    float3 WorldCoords;
    WorldCoords.x = -(CP->cameraRotationMatrix[0][0]*CameraCoords.x + CP->cameraRotationMatrix[0][1]*CameraCoords.y + CP->cameraRotationMatrix[0][2]*CameraCoords.z) + CP->cameraSensorPosition.x;
    WorldCoords.y = -(CP->cameraRotationMatrix[1][0]*CameraCoords.x + CP->cameraRotationMatrix[1][1]*CameraCoords.y + CP->cameraRotationMatrix[1][2]*CameraCoords.z) + CP->cameraSensorPosition.y;
    WorldCoords.z = -(CP->cameraRotationMatrix[2][0]*CameraCoords.x + CP->cameraRotationMatrix[2][1]*CameraCoords.y + CP->cameraRotationMatrix[2][2]*CameraCoords.z) + CP->cameraSensorPosition.z;
    return WorldCoords;
}

__device__ float3 WorldToCamera(float3 WorldCoords, CameraParameters *CP){
    //Applies the camera rotation matrix to rotate a coordinate in the camera coord. system to the world coord. system
    float3 TminusW;
    TminusW.x = CP->cameraSensorPosition.x - WorldCoords.x;
    TminusW.y = CP->cameraSensorPosition.y - WorldCoords.y;
    TminusW.z = CP->cameraSensorPosition.z - WorldCoords.z;

    float3 CameraCoords;
    CameraCoords.x = CP->cameraRotationMatrix[0][0]*TminusW.x + CP->cameraRotationMatrix[1][0]*TminusW.y + CP->cameraRotationMatrix[2][0]*TminusW.z;
    CameraCoords.y = CP->cameraRotationMatrix[0][1]*TminusW.x + CP->cameraRotationMatrix[1][1]*TminusW.y + CP->cameraRotationMatrix[2][1]*TminusW.z;
    CameraCoords.z = CP->cameraRotationMatrix[0][2]*TminusW.x + CP->cameraRotationMatrix[1][2]*TminusW.y + CP->cameraRotationMatrix[2][2]*TminusW.z;
    return CameraCoords;
}

__device__ void ThinLens(float rayXin, float rayYin, float rayPhiIn, float rayThetaIn, float &CamX, float &CamY, CameraParameters *CP){
    //Transfers the rays according to a thin lens model
    float rayPhiOut = rayPhiIn - rayXin/(CP->lensFocalLength); //Ray angles at the lens (image side)
    float rayThetaOut = rayThetaIn - rayYin/(CP->lensFocalLength);
    
    //Project onto camera
    CamX = rayXin + rayPhiOut * CP->lensZlocation;
    CamY = rayYin + rayThetaOut * CP->lensZlocation;
}

__device__ void ThickLens(float rayXin, float rayYin, float rayPhiIn, float rayThetaIn, float &CamX, float &CamY, CameraParameters *CP){
    //Raytraces rays inside the thick lens.
    //Assumptions: Biconvex; glass material; both radii are the same; minimum thickness = 5mm; center of lens is placed at the "lens z location"

    //Finds the radius of the biconvex lens with the lensmaker equation
    float thickness = 5e-3; //meters
    float ior = 1.51509; //N-BK7
    float lensDiameter = CP->lensFocalLength / CP->lensFnumber;
    float r = lensDiameter / 2.0; //Radius of the aperture

    float b = -2*(ior-1)*CP->lensFocalLength;
    float c = -thickness * CP->lensFocalLength * (ior - 1) * (ior - 1) / ior;
    float R = (-b + sqrt(b * b - 4.0 * c)) / 2.0; //Solves quadratic equation (only positive root)
    
    //Finds where the spherical surface centers are
    float zSphereCenter = sqrt(R * R - r * r) - thickness/2.0; //Sphere center z coord. w.r.t. thin lens center
    float3 SphereCenter = {0, 0, zSphereCenter};
    float3 PointInsideSphere = {rayXin, rayYin, 0.0};
    float3 IncomingRayVector = {rayPhiIn, rayThetaIn, 1.0};
    
    //Ray-sphere intersection to find where ray enters lens https://www.scratchapixel.com/lessons/3d-basic-rendering/minimal-ray-tracer-rendering-simple-shapes/ray-sphere-intersection.html
    float3 L = subtractVectors(SphereCenter, PointInsideSphere);
    float tca = abs(dotVectors(L, IncomingRayVector)); //tca = L dot D
    float l2 = vectorNorm(L); //length of L
    float thc = sqrt(R * R - (l2 * l2 - tca * tca));
    float t0 = tca - thc;
    float3 P1 = addVectors(PointInsideSphere, vectorScalarMul(IncomingRayVector, t0)); //This is where the ray first intersects the lens

    //Refracts the ray inside the lens
    float3 SphereNormal = subtractVectors(P1, SphereCenter);
    SphereNormal = unitVector(SphereNormal);
    IncomingRayVector = unitVector(IncomingRayVector);
    //Refraction using this https://physics.stackexchange.com/questions/435512/snells-law-in-vector-form [This was not completely correct. We need to take the negative solution for the answer by Frobenius (eq 10, meaning we flip the sign of the square root term in eq 11). Then we make t=-t in eq 11. That seemed to work. Otherwise the rays are diverged instead of converged.
    float nDotI = dotVectors(SphereNormal, IncomingRayVector);
    float c1 = sqrt(1 - (1/ior) * (1/ior) * (1 - nDotI * nDotI));
    float3 nDotI_n = vectorScalarMul(SphereNormal, nDotI / ior);
    float3 muI = vectorScalarMul(IncomingRayVector, 1 / ior);
    float3 TransmittedRayVector = subtractVectors(subtractVectors(muI, vectorScalarMul(SphereNormal, c1)),nDotI_n);
    TransmittedRayVector = vectorScalarMul(unitVector(TransmittedRayVector), -1.0); //Make sure the transmitted ray is unitary

    //Transmit the ray inside the lens to the other side (Ray-sphere intersection again)
    float3 SphereCenter2 = {0, 0, -zSphereCenter}; //center of the other face
    float3 LL = subtractVectors(SphereCenter2, P1);
    tca = abs(dotVectors(LL, TransmittedRayVector)); //tca = L dot D
    l2 = vectorNorm(LL); //length of LL
    thc = sqrt(R * R - (l2 * l2 - tca * tca));
    float t1 = tca - thc;
    float3 P2 = addVectors(P1, vectorScalarMul(TransmittedRayVector, t1)); //This is where the ray intersects the other side of the lens

    //Refracts the ray outside the lens
    float3 SphereNormal2 = subtractVectors(P2, SphereCenter2);
    SphereNormal2 = unitVector(SphereNormal2);
    float3 IncomingRayVector2 = unitVector(TransmittedRayVector); //transmitted becomes incoming
    nDotI = dotVectors(SphereNormal2, IncomingRayVector2);
    c1 = sqrt(1 - ior * ior * (1 - nDotI * nDotI));
    nDotI_n = vectorScalarMul(SphereNormal2, nDotI * ior);
    muI = vectorScalarMul(IncomingRayVector2, ior);
    float3 TransmittedRayVector2 = subtractVectors(subtractVectors(muI,vectorScalarMul(SphereNormal2, c1)),nDotI_n); //Ray now going to the camera
    TransmittedRayVector2 = vectorScalarMul(unitVector(TransmittedRayVector2), -1.0); //Make sure the transmitted ray is unitary
    
    //printf("{{Ray=[%f,%f,%f];P1=[%f,%f,%f];P2=[%f,%f,%f];D1i=[%f,%f,%f];D1t=[%f,%f,%f];D2i=[%f,%f,%f];D2t=[%f,%f,%f];N1=[%f,%f,%f];N2=[%f,%f,%f];}}  ", rayXin, rayYin, 0.0, P1.x, P1.y, P1.z, P2.x, P2.y, P2.z
    //    , IncomingRayVector.x, IncomingRayVector.y, IncomingRayVector.z, TransmittedRayVector.x, TransmittedRayVector.y, TransmittedRayVector.z
    //    , IncomingRayVector2.x, IncomingRayVector2.y, IncomingRayVector2.z, TransmittedRayVector2.x, TransmittedRayVector2.y, TransmittedRayVector2.z
    //    , SphereNormal.x, SphereNormal.y, SphereNormal.z, SphereNormal2.x, SphereNormal2.y, SphereNormal2.z);
       
    //Project onto camera [Ray-plane intersection] see https://www.scratchapixel.com/lessons/3d-basic-rendering/minimal-ray-tracer-rendering-simple-shapes/ray-plane-and-ray-disk-intersection.html
    float3 CamNormal = {0.0, 0.0, 1.0}; // lens plane normal
    float3 CamCenter = {0.0, 0.0, (float) CP->lensZlocation};
    float3 p0_l0 = subtractVectors(CamCenter, P2);
    float t = dotVectors(p0_l0, CamNormal)/dotVectors(TransmittedRayVector2, CamNormal);
    float3 CamPoint = addVectors(P2,vectorScalarMul(TransmittedRayVector2, t));

    CamX = CamPoint.x;
    CamY = CamPoint.y;
}

__global__ void traceRays(unsigned int *renderedImg, float3 *Particles, RendererParameters *RP, CameraParameters *CP, curandState *state, int *IntegratorMode) {
    //This tracerays function renders the image produced by each particle.
    int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleIdx >= RP->nParticles){ return; } //Idles if pixels beyond camera sensor size
    
    //Gets the coordinate of the particle in world and camera coordinates
    float3 ThisParticleW = Particles[particleIdx];
    float3 ThisParticleC = WorldToCamera(ThisParticleW, CP);

    if (RP->IOR_Scale == 0){
        //No refraction through the domain, so there's no need to raytrace. Just uses transfer matrices.
        float rLens, thetaLens; //For randomly sampling rays on lens
        float rayPhi1, rayTheta1; //At the lens input plane
        float lensDiameter = CP->lensFocalLength / CP->lensFnumber;
        float rayx_lens; float rayy_lens;
        float rayx_cam; float rayy_cam;

        for (int ray = 0; ray<(RP->RaysTracedPerPixel); ray++){
            //Randomly samples rays
            rLens = sqrt(curand_uniform(&state[particleIdx])) * (lensDiameter/2);        
            thetaLens = curand_uniform(&state[particleIdx]) * 2 * PI;  

            rayx_lens = cos(thetaLens) * rLens; //Ray positions at the lens
            rayy_lens = sin(thetaLens) * rLens;

            rayPhi1 = (rayx_lens - ThisParticleC.x) / (ThisParticleC.z - CP->lensZlocation); //Ray angles at the lens input plane
            rayTheta1 = (rayy_lens - ThisParticleC.y) / (ThisParticleC.z - CP->lensZlocation);

            if (RP->LensModel == THINLENS){
                ThinLens(rayx_lens,rayy_lens,rayPhi1,rayTheta1,rayx_cam,rayy_cam,CP); //Applies a thin lens model to generate image   
            }else if (RP->LensModel == THICKLENS){
                ThickLens(rayx_lens,rayy_lens,rayPhi1,rayTheta1,rayx_cam,rayy_cam,CP); //Applies a thick [biconvex] lens model to generate image   
            }

            //Finds which pixel to update
            int x_px = (int) floor((rayx_cam / ((float) CP->sensorWidth) + 0.5) * (float) CP->ImageWidthPixels);
            int y_px = (int) floor((rayy_cam / ((float) CP->sensorHeight) + 0.5) * (float) CP->ImageHeightPixels);
            int pixelIndex = (y_px * CP->ImageWidthPixels) + x_px;
            if (!((x_px < 0) || (y_px < 0) || (x_px >= CP->ImageWidthPixels) || (y_px >= CP->ImageHeightPixels))){
                atomicAdd(&renderedImg[pixelIndex], 1); 
            }
            if (particleIdx == 17000){
                printf("%d,%d,%d,%u\n", particleIdx, ray,pixelIndex,renderedImg[pixelIndex]);                    
            }
        }
    }else{
        //Performs raytracing with refraction on. [to be built]

    }
    return;
}

__global__ void zeroImage(unsigned int *renderedImg, CameraParameters *CP) {
    //Zeros the image before starting computations
    int x_px = blockIdx.x * blockDim.x + threadIdx.x;
    int y_px = blockIdx.y * blockDim.y + threadIdx.y;

    if ((x_px < CP->ImageWidthPixels) && (y_px < CP->ImageHeightPixels)){
        renderedImg[(y_px * CP->ImageWidthPixels) + x_px] = 0;        
    }
    return;
}

#pragma endregion



// ====================================================================================== 
// ====================================================================================== 
// ==================================Main Function======================================= 
// ====================================================================================== 
// ====================================================================================== 

int main() {
    
    clock_t t0, t;
    t0 = clock();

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

    //Figures out how many VTK files to render by looking into the filename convention
    vector <string> ParticleFileList;
    vector <int> ParticleFileNumber;
    path pathObj(RenderConfig.ParticleFile);
    string ParticlePath = pathObj.parent_path().string();
    string ParticleFileName = pathObj.filename().string();
    
    //First let's see if the string <frame> is even used here
    size_t pos = ParticleFileName.find("<frame>");
    if (pos == std::string::npos) {
        //String <frame> not used, so must be a single file.
        printf("No pattern <frame> found, so using the full file name below as the VTK file:\n %s\n",RenderConfig.ParticleFile.c_str());
        ParticleFileList.push_back(RenderConfig.ParticleFile);
        ParticleFileNumber.push_back(0);
    }else{        
        //String <frame> not used, so let's find all instances of files using that string
        string BeforeFrame = ParticleFileName.substr(0,pos);
        string AfterFrame = ParticleFileName.substr(pos+7, ParticleFileName.length()-(pos+7));

        replace(ParticleFileName,"<frame>","\\d+\\");
        regex regex_pattern(ParticleFileName);

        printf("Searching Directory %s \n for files of the pattern %s...\n", ParticlePath.c_str(), ParticleFileName.c_str());
        for (const auto& entry : directory_iterator(ParticlePath)) { //Goes through the directory and finds the files
            string ThisFileName = entry.path().filename().string();
            printf("Looking at file %s...\n",ThisFileName.c_str());
            if (is_regular_file(entry) && regex_match(ThisFileName, regex_pattern)) {
                string ss = ThisFileName;
                eraseSubStr(ss,BeforeFrame);
                eraseSubStr(ss,AfterFrame);
                
                int number = std::stoi(ss);
                printf("-- File matches expression. File Number = %d.\n",number);
                ParticleFileList.push_back(entry.path().string());
                ParticleFileNumber.push_back(number);
            }
        }
    }

    //We only read one file with the IOR box
    BoxContents VTK_Contents;
    //Reads the box contents file
    printf("==============Reading Box Data File '%s'...==============\n", RenderConfig.BoxDataFile.c_str());
    if (RenderConfig.IOR_Scale != 0){
        if (!ReadVTK_IOR(RenderConfig.BoxDataFile, VTK_Contents)) {
            //Aborts; file format is wrong.
            printf("Error reading box data file! Aborting.\n");
            return 0;
        }
    }else{
        //IOR is zero
        printf("RP_IORScale is zero, therefore no need to open the IOR file.\n");
    }
    
    //Now let's go through all VTK boxes and render each of them!
    for(int vtkIdx=0; vtkIdx < ParticleFileList.size(); vtkIdx++){
        int ThisFileNumber = ParticleFileNumber[vtkIdx];
        string ThisParticleFile = ParticleFileList[vtkIdx];

        //Reads the particle file
        printf("==============Reading Particle File '%s'...==============\n", ThisParticleFile.c_str());
        if (!ReadVTK_Particles(ThisParticleFile, &VTK_Contents)) {
            //Aborts; file format is wrong.
            printf("Error reading particles file! Aborting.\n");
            return 0;
        }
        t = clock() - t0;
        double time_Read = ((double)t)/CLOCKS_PER_SEC; // in seconds
        printf("\nFile Reading Time: %f s\n",time_Read);

        //Defines the size of the grid step for integration
        RenderConfig.GridDelta.x = RenderConfig.BoxSize.x/VTK_Contents.BoxGridSize.x;
        RenderConfig.GridDelta.y = RenderConfig.BoxSize.y/VTK_Contents.BoxGridSize.y;
        RenderConfig.GridDelta.z = RenderConfig.BoxSize.z/VTK_Contents.BoxGridSize.z;
        RenderConfig.StepSize = min(min(RenderConfig.BoxSize.x/(VTK_Contents.BoxGridSize.x*2), RenderConfig.BoxSize.y/(VTK_Contents.BoxGridSize.y*2)), RenderConfig.BoxSize.z/(VTK_Contents.BoxGridSize.z*2));

        t0 = clock();

        printf("Allocating GPU Memory...\n");
        //Configure Renderer
        RendererParameters *d_RenderConfig;
        cudaMalloc(&d_RenderConfig, sizeof(RendererParameters));
        cudaMemcpy(d_RenderConfig, &RenderConfig, sizeof(RendererParameters), cudaMemcpyHostToDevice);

        //Add particles
        printf("Particles...\n");
        float3 *d_Particles;
        cudaMalloc(&d_Particles, sizeof(float3) * VTK_Contents.nParticles);
        cudaMemcpy(d_Particles, VTK_Contents.Particles, sizeof(float3) * VTK_Contents.nParticles, cudaMemcpyHostToDevice);
        
        // These are just pointers to the same array
        float *boxIOR = VTK_Contents.IOR_Field; 

        if (RenderConfig.IOR_Scale != 0){
            //Loads the 3D texture to memory
            cudaExtent extent;	extent.width = VTK_Contents.BoxGridSize.x;	extent.height = VTK_Contents.BoxGridSize.y; extent.depth = VTK_Contents.BoxGridSize.z;
            cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
            cudaMalloc3DArray(&d_boxIOR,&desc,extent,cudaArrayDefault);

            cudaMemcpy3DParms copyParams = {0};
            copyParams.srcPtr = make_cudaPitchedPtr(boxIOR, extent.width*sizeof(float), extent.width, extent.height);
            copyParams.dstArray = d_boxIOR;
            copyParams.extent = extent;
            copyParams.kind = cudaMemcpyHostToDevice;
            cudaMemcpy3D(&copyParams); 

            IORtexture.addressMode[0] = cudaAddressModeClamp;
            IORtexture.addressMode[1] = cudaAddressModeClamp; 
            IORtexture.addressMode[2] = cudaAddressModeClamp; 
            IORtexture.filterMode = cudaFilterModeLinear;
            IORtexture.normalized = true;
            cudaBindTextureToArray(IORtexture, d_boxIOR, desc); 

            //Allocates memory for the boxes
            cudaMalloc(&d_boxIOR, VTK_Contents.totalBoxElements);
            cudaDeviceSynchronize(); 
        }

        t = clock() - t0;
        double time_GPU = ((double)t)/CLOCKS_PER_SEC; // in seconds
        printf("Raytracer - GPU Memory Allocation: %f s\n",time_GPU);
        
        printf("Total Number of Cameras: %d\n", CameraConfigVector.size());
        printf("====================================================\n");
        for (int currentCamera = 0; currentCamera < CameraConfigVector.size(); currentCamera++){
            printf("=============Rendering Camera %d =============\n", currentCamera); 
            RenderConfig.nParticles = VTK_Contents.nParticles;
            cudaMemcpy(d_RenderConfig, &RenderConfig, sizeof(RendererParameters), cudaMemcpyHostToDevice); //Updates render config

            //Configure Camera
            CameraParameters CameraConfig;  CameraParameters *d_CameraConfig;
            CameraConfig = CameraConfigVector[currentCamera]; //Assigns current camera view to this camera
            InitializeCameraRotationMatrix(CameraConfig);

            cudaMalloc(&d_CameraConfig, sizeof(CameraParameters));
            cudaMemcpy(d_CameraConfig, &CameraConfig, sizeof(CameraParameters), cudaMemcpyHostToDevice);

            // Allocate CPU memory
            unsigned int *renderedImg; unsigned int *d_renderedImg; 
            unsigned int arraySize = sizeof(unsigned int) * CameraConfig.ImageWidthPixels * CameraConfig.ImageHeightPixels;
            renderedImg = (unsigned int*)malloc(arraySize);

            // Loads other variables to GPU Memory
            cudaMalloc(&d_renderedImg, arraySize);
            cudaMemcpy(d_renderedImg, renderedImg, arraySize, cudaMemcpyHostToDevice);

            cudaDeviceSynchronize();
            
            printf("Raytracer - Memory CPU to GPU - OK\n");

            //Presizes Kernel size
            dim3 threadsPerBlock(RenderConfig.NumberOfThreadsPerSide);
            dim3 numBlocks(ceil((double) VTK_Contents.nParticles / (double) threadsPerBlock.x));   
            dim3 threadsPerBlock2D(16,16);
            dim3 numBlocks2D(ceil((double) CameraConfig.ImageWidthPixels / 16.0), ceil((double) CameraConfig.ImageHeightPixels / 16.0));   

            curandState *d_state;
            cudaMalloc(&d_state, threadsPerBlock.x * threadsPerBlock.y * numBlocks.x * numBlocks.y); //Preallocates slightly more to ensure no memory access error happens.
        
            int Integrator_Mode; //Selects integrator mode depending on whether there is an index of refraction field.
            if (RenderConfig.IOR_Scale == 0){
                Integrator_Mode= EmissionOnly; 
            }else{
                Integrator_Mode = EmissionAndRefractionEuler;
                //Integrator_Mode = EmissionAndRefractionRK4;
            }
            int *d_Integrator_Mode;
            cudaMalloc(&d_Integrator_Mode, sizeof(int)); 
            cudaMemcpy(d_Integrator_Mode, &Integrator_Mode, sizeof(int), cudaMemcpyHostToDevice);
            
            //Apply Raytracer Kernel
            initRng<<<numBlocks, threadsPerBlock>>>(d_state, d_RenderConfig); //initializes Random generator
            zeroImage<<<numBlocks2D, threadsPerBlock2D>>>(d_renderedImg, d_CameraConfig); //zeros the image
            cudaDeviceSynchronize(); // Makes sure the raytracing doesn't start yet
            traceRays<<<numBlocks, threadsPerBlock>>>(d_renderedImg, d_Particles, d_RenderConfig, d_CameraConfig, d_state, d_Integrator_Mode); //raytracing loop
            cudaDeviceSynchronize();
            printf("Raytracer - Raytracing - OK\n");

            //Extracts array from GPU Memory
            cudaMemcpy(renderedImg, d_renderedImg, arraySize, cudaMemcpyDeviceToHost); 
            
            t = clock() - t0;
            double time_memory2 = ((double)t)/CLOCKS_PER_SEC; // in seconds
            printf("Raytracer - GPU Time: %f s\n",time_memory2);

            //Writes the image out as a bitmap
            cimg_library::CImg<unsigned int> c_img(CameraConfig.ImageWidthPixels,CameraConfig.ImageHeightPixels); 
            cimg_forXY(c_img,x,y) {
                int ThisPixel = renderedImg[(y * CameraConfig.ImageWidthPixels) + x];
                c_img(x,y) = ThisPixel;      
            }
            unsigned int min_val = c_img.min();
            unsigned int max_val = c_img.max();

            std::cout << "Minimum pixel value: " << min_val << std::endl;
            std::cout << "Maximum pixel value: " << max_val << std::endl;

            c_img.normalize(0, 255); // Normalizes

            char renderFile[100];
            sprintf(renderFile, "Render_Frame_%d_Camera_%d.bmp",ThisFileNumber,currentCamera);
            
            string s_renderFile(renderFile);
            printf("Filename = %s \n",s_renderFile.c_str());
            c_img.save(s_renderFile.c_str());

            //Frees memory (Temporary camera variables)
            free(renderedImg); cudaFree(d_renderedImg); cudaFree(d_CameraConfig); 
        }
        
        printf("====================================================\n");

        //Frees memory (Heavy stuff)
        if (RenderConfig.IOR_Scale != 0){
            free(boxIOR); cudaFree(d_boxIOR); 
        }
        cudaFree(d_RenderConfig); cudaFree(d_Particles); 
    }
    return 0;
}





