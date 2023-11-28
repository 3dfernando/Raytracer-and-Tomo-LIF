//==============================================================
//==============================================================
//====================CUDA ART Tomography=======================
//==============================================================
//==============================================================
//Developed by Fernando Zigunov and John Charonko (2023) - Extreme Fluids Group - Los Alamos National Laboratory
//R01: Added CPU code 
//R02: Added rectangular box capability
//R03: Changed box definition to include (RP_BoxOrigin) for volumes offset from origin.
//     Added option to change pixel order (RP_PixelOrder)
//     Changed calibration parameters to include pinhole & polynomial camera calibrations.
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
#include "Eigen/Eigen"
#define cimg_display 0 
#include "CImg.h"


//using namespace cimg_library;
using namespace std;
using namespace Eigen;

#define PI 3.141592653589793

#define MaxCameras 256 //Maximum number of cameras possible in the file (256 is already egregious!!)
#define PaddingVoxels 5 //Number of voxels to be discarded when computing the cross-correlation quality

#define ART 0 //Flag to indicate the algorithm to use
#define SART 1 //Flag to indicate the algorithm to use
#define MART 2 //Flag to indicate the algorithm to use

#define PXORDER_BRIGHTNESS 0 //Flag to indicate the pixel scheduling
#define PXORDER_RASTER 1 //Flag to indicate the pixel scheduling
#define PXORDER_RANDOM 2 //Flag to indicate the pixel scheduling

#define CAM_MODEL_RAYTRACE 0 //Flag to specify camera model
#define CAM_MODEL_POLYNOMIAL 1 //Flag to specify camera model
#define CAM_MODEL_PINHOLE 2 //Flag to specify camera model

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

struct double2 {
    double x, y;

    double2(double x, double y)
    {
        this->x = x;
        this->y = y;
    }
    double2()
    {
        this->x = 0;
        this->y = 0;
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
    int ReconstructionIterations = 1; //Number of reconstruction iterations on the Tomography algorithm
    int TomographyAlgorithm = ART; //Tomography Algorithm Used
    int PixelOrder = PXORDER_BRIGHTNESS; //Pixel Scheduling Used
    int CameraModel = CAM_MODEL_RAYTRACE; //Definition of the camera model
    string CameraModelFileName; //Contains the file name for the camera model XX.conf file when CAM_MODEL_POLYNOMIAL is specified
    double gammaRelaxationFactor = 0.1; //Relaxation factor for the ART algorithm
    double3 BoxSize = {0.1, 0.1, 0.1}; //Size of the box where 3D data is contained within [m]
    double3 BoxOrigin = { 0.0, 0.0, 0.0 }; //Size of the box where 3D data is contained within [m]
    int3 BoxGridPoints = { 128, 128, 128 }; //Number of grid points in the box
    string BoxOutputFile; //Contains the string with the box data file.
    string CameraFileName; //Contains the string with the camera file name structure for the tomography algorithm
    double StepSize; //Step size for integrator
    double3 GridDelta; //Delta value for derivative approximation     
    int TomographyIteration = 0; //Variable to store current iteration to pass to the tomography function for printout
    int CurrentFrame = 0; //Variable to store current frame to pass to the tomography function for printout
    float VolumeBlur = 0.0; //Amount of blur (in voxel) after volume reconstruction
 } ; // Structure to define the parameters of the renderer; initializes to default values

 
 struct PolynomialParameters {
     double zPosition; //z position in mm
     double ox; double fx; double oy; double fy;
     double s0; double t0; double nx; double ny;
     double a0; double as; double as2; double as3; double at; double at2; double at3; double ast; double ast2; double as2t; // Polynomial coefficients for x
     double b0; double bs; double bs2; double bs3; double bt; double bt2; double bt3; double bst; double bst2; double bs2t; // Polynomial coefficients for y
 };//Structure to define the polynomial coefficients for a given Z plane

 struct PolynomialParametersReverse {
     double a0; double ax; double ax2; double ax3; double ay; double ay2; double ay3; double axy; double axy2; double ax2y; // Polynomial coefficients for x
     double b0; double bx; double bx2; double bx3; double by; double by2; double by3; double bxy; double bxy2; double bx2y; // Polynomial coefficients for y
     double zPos; //z coordinate for this plane
 };//Structure to define the polynomial coefficients of the third-order polynomial equation to be solved to convert from camera pixel coordinates to world coordinates (at a given z)

 struct PinholeParameters {
     double rx; double ry; double rz; 
     double tx; double ty; double tz; 
     double fx; double fy; double spx; double x0; double y0; 
     double k1; double k2; double p1; double p2; 
 };//Structure to define the pinhole calibration

 struct PinholeParametersReverse {
     double a0; double ax; double ax2; double ay; double ay2; double axy; // Polynomial coefficients for x
     double b0; double bx; double bx2; double by; double by2; double bxy; // Polynomial coefficients for x
     double zPos; //z coordinate for this plane
 };//Structure to define the polynomial coefficients for a given Z plane for the reverse pinhole camera (at a given z)

struct CameraParameters {
    //1. Parameters for pinhole-like camera model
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

    //2. Polynomial fit camera model
    vector<PolynomialParameters> PlanesWC; //Vector of parameters for each plane (World to Camera)
    vector<PolynomialParametersReverse> PlanesCW; //Vector of parameters for each plane (Camera to World)

    //3. Pinhole fit camera model
    PinholeParameters PinholeModel; //Parameters for the pinhole camera model (World to Camera)
    vector<PinholeParametersReverse> PinholeReverse; //Vector of polynomials for each plane in the pinhole model (World to Camera)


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

double InterpolateDoubles(double a, double b, double weight) {
    return a + weight * (b - a);
}

PolynomialParameters InterpolatePolynomialParameters(CameraParameters ThisCamera, double zVal) {
    //This function gets a linearly interpolated polynomial (or extrapolated) for this camera and a given z coordinate (in meters)

    double z_mm = zVal * 1000.0; //DaVis uses millimeters so we need to convert to mm

    int prevPlane = -1000; int nextPlane = -1000;
    for (int plane = 0; plane < ThisCamera.PlanesWC.size(); plane++) {
        PolynomialParameters ThisPlane = ThisCamera.PlanesWC[plane];
        if (ThisPlane.zPosition > z_mm) {
            prevPlane = plane - 1;
            nextPlane = plane;
            break;
        }
    }

    if (prevPlane == -1) {
        //z_mm is before the first plane so we extrapolate 
        prevPlane = 0;
        nextPlane = 1;
    }
    else if (prevPlane == -1000) {
        //z_mm is after the last plane (i.e., none of the planes z position is after z_mm) so we extrapolate the other way
        prevPlane = ThisCamera.PlanesWC.size() - 2;
        nextPlane = ThisCamera.PlanesWC.size() - 1;
    }

    //Now computes the interpolation/extrapolation coefficient
    double prevPlaneZ = ThisCamera.PlanesWC[prevPlane].zPosition;
    double nextPlaneZ = ThisCamera.PlanesWC[nextPlane].zPosition;
    double InterpWeight = (z_mm - prevPlaneZ) / (nextPlaneZ - prevPlaneZ);

    //Computes a new plane now with these coefficients
    PolynomialParameters PlaneBefore = ThisCamera.PlanesWC[prevPlane];
    PolynomialParameters PlaneAfter = ThisCamera.PlanesWC[nextPlane];
    PolynomialParameters ThisPlane;

    ThisPlane.ox = InterpolateDoubles(PlaneBefore.ox, PlaneAfter.ox, InterpWeight);
    ThisPlane.fx = InterpolateDoubles(PlaneBefore.fx, PlaneAfter.fx, InterpWeight);
    ThisPlane.oy = InterpolateDoubles(PlaneBefore.oy, PlaneAfter.oy, InterpWeight);
    ThisPlane.fy = InterpolateDoubles(PlaneBefore.fy, PlaneAfter.fy, InterpWeight);
    ThisPlane.s0 = InterpolateDoubles(PlaneBefore.s0, PlaneAfter.s0, InterpWeight);
    ThisPlane.t0 = InterpolateDoubles(PlaneBefore.t0, PlaneAfter.t0, InterpWeight);
    ThisPlane.nx = InterpolateDoubles(PlaneBefore.nx, PlaneAfter.nx, InterpWeight);
    ThisPlane.ny = InterpolateDoubles(PlaneBefore.ny, PlaneAfter.ny, InterpWeight);

    ThisPlane.a0 = InterpolateDoubles(PlaneBefore.a0, PlaneAfter.a0, InterpWeight);
    ThisPlane.as = InterpolateDoubles(PlaneBefore.as, PlaneAfter.as, InterpWeight);
    ThisPlane.as2 = InterpolateDoubles(PlaneBefore.as2, PlaneAfter.as2, InterpWeight);
    ThisPlane.as3 = InterpolateDoubles(PlaneBefore.as3, PlaneAfter.as3, InterpWeight);
    ThisPlane.at = InterpolateDoubles(PlaneBefore.at, PlaneAfter.at, InterpWeight);
    ThisPlane.at2 = InterpolateDoubles(PlaneBefore.at2, PlaneAfter.at2, InterpWeight);
    ThisPlane.at3 = InterpolateDoubles(PlaneBefore.at3, PlaneAfter.at3, InterpWeight);
    ThisPlane.ast = InterpolateDoubles(PlaneBefore.ast, PlaneAfter.ast, InterpWeight);
    ThisPlane.ast2 = InterpolateDoubles(PlaneBefore.ast2, PlaneAfter.ast2, InterpWeight);
    ThisPlane.as2t = InterpolateDoubles(PlaneBefore.as2t, PlaneAfter.as2t, InterpWeight);

    ThisPlane.b0 = InterpolateDoubles(PlaneBefore.b0, PlaneAfter.b0, InterpWeight);
    ThisPlane.bs = InterpolateDoubles(PlaneBefore.bs, PlaneAfter.bs, InterpWeight);
    ThisPlane.bs2 = InterpolateDoubles(PlaneBefore.bs2, PlaneAfter.bs2, InterpWeight);
    ThisPlane.bs3 = InterpolateDoubles(PlaneBefore.bs3, PlaneAfter.bs3, InterpWeight);
    ThisPlane.bt = InterpolateDoubles(PlaneBefore.bt, PlaneAfter.bt, InterpWeight);
    ThisPlane.bt2 = InterpolateDoubles(PlaneBefore.bt2, PlaneAfter.bt2, InterpWeight);
    ThisPlane.bt3 = InterpolateDoubles(PlaneBefore.bt3, PlaneAfter.bt3, InterpWeight);
    ThisPlane.bst = InterpolateDoubles(PlaneBefore.bst, PlaneAfter.bst, InterpWeight);
    ThisPlane.bst2 = InterpolateDoubles(PlaneBefore.bst2, PlaneAfter.bst2, InterpWeight);
    ThisPlane.bs2t = InterpolateDoubles(PlaneBefore.bs2t, PlaneAfter.bs2t, InterpWeight);

    ThisPlane.zPosition = z_mm;

    return ThisPlane;
}

double2 PolynomialWorldToCamera(double2 WorldXY, PolynomialParameters ThisPolynomial) {
    //This applies the forward transform function (world coordinates to camera coordinates).
    //It assumes a z plane has already been selected (z is known and given by ThisPolynomial)

    double xPrime = (WorldXY.x - ThisPolynomial.ox) / ThisPolynomial.fx;
    double yPrime = (WorldXY.y - ThisPolynomial.oy) / ThisPolynomial.fy;

    double s = 2 * (xPrime - ThisPolynomial.s0) / ThisPolynomial.nx;
    double t = 2 * (yPrime - ThisPolynomial.t0) / ThisPolynomial.ny;

    double dx = ThisPolynomial.a0 + ThisPolynomial.as * s + ThisPolynomial.as2 * s * s + ThisPolynomial.as3 * s * s * s + ThisPolynomial.at * t + ThisPolynomial.at2 * t * t + ThisPolynomial.at3 * t * t * t + ThisPolynomial.ast * s * t + ThisPolynomial.ast2 * s * t * t + ThisPolynomial.as2t * s * s * t;
    double dy = ThisPolynomial.b0 + ThisPolynomial.bs * s + ThisPolynomial.bs2 * s * s + ThisPolynomial.bs3 * s * s * s + ThisPolynomial.bt * t + ThisPolynomial.bt2 * t * t + ThisPolynomial.bt3 * t * t * t + ThisPolynomial.bst * s * t + ThisPolynomial.bst2 * s * t * t + ThisPolynomial.bs2t * s * s * t;

    double2 Result;
    Result.x = xPrime - dx;
    Result.y = yPrime - dy;

    return Result;
}

double2 PinholeWorldToCamera(double3 WorldXYZ, PinholeParameters ThisPinhole) {
    //This applies the forward transform function (world coordinates to camera coordinates).

    double cx = cos(ThisPinhole.rx); double sx = sin(ThisPinhole.rx);
    double cy = cos(ThisPinhole.ry); double sy = sin(ThisPinhole.ry);
    double cz = cos(ThisPinhole.rz); double sz = sin(ThisPinhole.rz);

    double tx = ThisPinhole.tx; double ty = ThisPinhole.ty; double tz = ThisPinhole.tz;
    double xw = WorldXYZ.x; double yw = WorldXYZ.y; double zw = WorldXYZ.z;

    double xc = tx + zw * (sx * sz + cx * cz * sy) - yw * (cx * sz - cz * sx * sy) + xw * (cy * cz);
    double yc = ty + yw * (cx * cz + sx * sz * sy) - zw * (cz * sx - cx * sy * sz) + xw * (cy * sz);
    double zc = tz + zw * (cx * cy) - xw * (sy) + yw * (cy * sx);

    double xPrime = xc / zc;
    double yPrime = yc / zc;
    double r2 = xPrime * xPrime + yPrime * yPrime;

    double xPPrime = xPrime * (1 + ThisPinhole.k1 * r2 + ThisPinhole.k2 * r2 * r2) + 2 * xPrime * yPrime * ThisPinhole.p1 + (r2 + 2 * xPrime * xPrime) * ThisPinhole.p2;
    double yPPrime = yPrime * (1 + ThisPinhole.k1 * r2 + ThisPinhole.k2 * r2 * r2) + 2 * xPrime * yPrime * ThisPinhole.p2 + (r2 + 2 * yPrime * yPrime) * ThisPinhole.p1;

    double2 Result;
    Result.x = (xPPrime * ThisPinhole.fx) / ThisPinhole.spx + ThisPinhole.x0;
    Result.y = (yPPrime * ThisPinhole.fy) / ThisPinhole.spx + ThisPinhole.y0;

    return Result;
}

double2 PolynomialCameraToWorld(double2 CameraXY, PolynomialParametersReverse ThisPolynomial) {
    //This applies the backward transform function (camera coordinates to world coordinates).
    //It assumes a z plane has already been selected (z is known and given by ThisPolynomial)
    //Returns in meters

    double x = CameraXY.x;
    double y = CameraXY.y;

    double2 Result;
    Result.x = ThisPolynomial.a0 + ThisPolynomial.ax * x + ThisPolynomial.ax2 * x * x + ThisPolynomial.ax3 * x * x * x + ThisPolynomial.ay * y + ThisPolynomial.ay2 * y * y + ThisPolynomial.ay3 * y * y * y + ThisPolynomial.axy * x * y + ThisPolynomial.axy2 * x * y * y + ThisPolynomial.ax2y * x * x * y;
    Result.y = ThisPolynomial.b0 + ThisPolynomial.bx * x + ThisPolynomial.bx2 * x * x + ThisPolynomial.bx3 * x * x * x + ThisPolynomial.by * y + ThisPolynomial.by2 * y * y + ThisPolynomial.by3 * y * y * y + ThisPolynomial.bxy * x * y + ThisPolynomial.bxy2 * x * y * y + ThisPolynomial.bx2y * x * x * y;

    Result.x = Result.x / 1000.0;
    Result.y = Result.y / 1000.0;

    return Result;
}

double2 PinholeCameraToWorld(double2 CameraXY, PinholeParametersReverse ThisPolynomial) {
    //This applies the backward transform function (camera coordinates to world coordinates).
    //It assumes a z plane has already been selected (z is known and given by ThisPolynomial)
    //Returns in meters

    double x = CameraXY.x;
    double y = CameraXY.y;

    double2 Result;
    Result.x = ThisPolynomial.a0 + ThisPolynomial.ax * x + ThisPolynomial.ax2 * x * x + ThisPolynomial.ay * y + ThisPolynomial.ay2 * y * y + ThisPolynomial.axy * x * y;
    Result.y = ThisPolynomial.b0 + ThisPolynomial.bx * x + ThisPolynomial.bx2 * x * x + ThisPolynomial.by * y + ThisPolynomial.by2 * y * y + ThisPolynomial.bxy * x * y;

    Result.x = Result.x / 1000.0;
    Result.y = Result.y / 1000.0;

    return Result;
}

VectorXd SolveLeastSquares(const MatrixXd& A, const VectorXd& b) {
    // Solve for x in the least squares sense
    VectorXd x = A.jacobiSvd(ComputeThinU | ComputeThinV).solve(b);
    return x;
}

void PrecomputeCameraToWorldFunction(vector<CameraParameters>& CPvec, RendererParameters& RP) {
    //This function will scan through all z planes and precompute the camera-world transformation function for every plane.

    if (RP.CameraModel == CAM_MODEL_POLYNOMIAL) {
        //Reverse function for Polynomial
        for (int cam = 0; cam < CPvec.size(); cam++) {
            double zVal; double zNorm;
            vector<PolynomialParametersReverse> CameraToWorldPolynomial;
            for (int zIdx = 0; zIdx < RP.BoxGridPoints.z; zIdx++) {
                zNorm = (double)zIdx / ((double)RP.BoxGridPoints.z - 1.0);
                zVal = (zNorm - 0.5) * RP.BoxSize.z + RP.BoxOrigin.z;

                PolynomialParametersReverse ThisPolynomialReverse;
                PolynomialParameters ThisPolynomial = InterpolatePolynomialParameters(CPvec[cam], zVal);

                //Creates a bunch of points for polynomial fit
                int Step = 32;
                int nStepsX = (RP.BoxGridPoints.x - 1) / Step + 1;
                int nStepsY = (RP.BoxGridPoints.y - 1) / Step + 1;
                int NumberOfElements = nStepsX * nStepsY;//Presizes matrices

                VectorXd Vec_WorldX(NumberOfElements);
                VectorXd Vec_WorldY(NumberOfElements);

                MatrixXd Matrix_CameraXY(NumberOfElements, 10); // 10 columns for all polynomial combinations used

                double xVal; double xNorm;
                double yVal; double yNorm;
                double2 WorldXY; double2 CameraXY;
                int allIdx = 0;
                for (int xIdx = 0; xIdx < RP.BoxGridPoints.x; xIdx += Step) {
                    xNorm = (double)xIdx / ((double)RP.BoxGridPoints.x - 1.0);
                    xVal = (xNorm - 0.5) * RP.BoxSize.x + RP.BoxOrigin.x;
                    for (int yIdx = 0; yIdx < RP.BoxGridPoints.y; yIdx += Step) {
                        yNorm = (double)yIdx / ((double)RP.BoxGridPoints.y - 1.0);
                        yVal = (yNorm - 0.5) * RP.BoxSize.y + RP.BoxOrigin.y;

                        WorldXY.x = xVal * 1000.0; //Convert to mm
                        WorldXY.y = yVal * 1000.0;

                        CameraXY = PolynomialWorldToCamera(WorldXY, ThisPolynomial);

                        //Puts the data into the corresponding matrix entry
                        Vec_WorldX(allIdx) = WorldXY.x;
                        Vec_WorldY(allIdx) = WorldXY.y;

                        Matrix_CameraXY(allIdx, 0) = 1.0;
                        Matrix_CameraXY(allIdx, 1) = CameraXY.x;
                        Matrix_CameraXY(allIdx, 2) = CameraXY.x * CameraXY.x;
                        Matrix_CameraXY(allIdx, 3) = CameraXY.x * CameraXY.x * CameraXY.x;
                        Matrix_CameraXY(allIdx, 4) = CameraXY.y;
                        Matrix_CameraXY(allIdx, 5) = CameraXY.y * CameraXY.y;
                        Matrix_CameraXY(allIdx, 6) = CameraXY.y * CameraXY.y * CameraXY.y;
                        Matrix_CameraXY(allIdx, 7) = CameraXY.x * CameraXY.y;
                        Matrix_CameraXY(allIdx, 8) = CameraXY.x * CameraXY.x * CameraXY.y;
                        Matrix_CameraXY(allIdx, 9) = CameraXY.x * CameraXY.y * CameraXY.y;

                        allIdx++;
                    }
                }

                VectorXd CoefficientsX = SolveLeastSquares(Matrix_CameraXY, Vec_WorldX);
                VectorXd CoefficientsY = SolveLeastSquares(Matrix_CameraXY, Vec_WorldY);

                ThisPolynomialReverse.a0 = CoefficientsX(0); ThisPolynomialReverse.b0 = CoefficientsY(0);
                ThisPolynomialReverse.ax = CoefficientsX(1); ThisPolynomialReverse.bx = CoefficientsY(1);
                ThisPolynomialReverse.ax2 = CoefficientsX(2); ThisPolynomialReverse.bx2 = CoefficientsY(2);
                ThisPolynomialReverse.ax3 = CoefficientsX(3); ThisPolynomialReverse.bx3 = CoefficientsY(3);
                ThisPolynomialReverse.ay = CoefficientsX(4); ThisPolynomialReverse.by = CoefficientsY(4);
                ThisPolynomialReverse.ay2 = CoefficientsX(5); ThisPolynomialReverse.by2 = CoefficientsY(5);
                ThisPolynomialReverse.ay3 = CoefficientsX(6); ThisPolynomialReverse.by3 = CoefficientsY(6);
                ThisPolynomialReverse.axy = CoefficientsX(7); ThisPolynomialReverse.bxy = CoefficientsY(7);
                ThisPolynomialReverse.ax2y = CoefficientsX(8); ThisPolynomialReverse.bx2y = CoefficientsY(8);
                ThisPolynomialReverse.axy2 = CoefficientsX(9); ThisPolynomialReverse.bxy2 = CoefficientsY(9);
                ThisPolynomialReverse.zPos = zVal;

                CameraToWorldPolynomial.push_back(ThisPolynomialReverse);
            }

            CPvec[cam].PlanesCW = CameraToWorldPolynomial;
        }
    }
    else if (RP.CameraModel == CAM_MODEL_PINHOLE) {
        //Reverse function for Pinhole
        for (int cam = 0; cam < CPvec.size(); cam++) {
            double zVal; double zNorm;
            vector<PinholeParametersReverse> CameraToWorldPinhole;
            for (int zIdx = 0; zIdx < RP.BoxGridPoints.z; zIdx++) {
                zNorm = (double)zIdx / ((double)RP.BoxGridPoints.z - 1.0);
                zVal = (zNorm - 0.5) * RP.BoxSize.z + RP.BoxOrigin.z;

                PinholeParametersReverse ThisPinholeReverse;

                //Creates a bunch of points for polynomial fit
                int Step = 32;
                int nStepsX = (RP.BoxGridPoints.x - 1) / Step + 1;
                int nStepsY = (RP.BoxGridPoints.y - 1) / Step + 1;
                int NumberOfElements = nStepsX * nStepsY;//Presizes matrices

                VectorXd Vec_WorldX(NumberOfElements);
                VectorXd Vec_WorldY(NumberOfElements);

                MatrixXd Matrix_CameraXY(NumberOfElements, 6); // 6 columns for all polynomial combinations used

                double xVal; double xNorm;
                double yVal; double yNorm;
                double3 WorldXYZ; double2 CameraXY;
                int allIdx = 0;
                for (int xIdx = 0; xIdx < RP.BoxGridPoints.x; xIdx += Step) {
                    xNorm = (double)xIdx / ((double)RP.BoxGridPoints.x - 1.0);
                    xVal = (xNorm - 0.5) * RP.BoxSize.x + RP.BoxOrigin.x;
                    for (int yIdx = 0; yIdx < RP.BoxGridPoints.y; yIdx += Step) {
                        yNorm = (double)yIdx / ((double)RP.BoxGridPoints.y - 1.0);
                        yVal = (yNorm - 0.5) * RP.BoxSize.y + RP.BoxOrigin.y;

                        WorldXYZ.x = xVal * 1000.0; //Convert to mm
                        WorldXYZ.y = yVal * 1000.0;
                        WorldXYZ.z = zVal * 1000.0;

                        CameraXY = PinholeWorldToCamera(WorldXYZ, CPvec[cam].PinholeModel);

                        //Puts the data into the corresponding matrix entry
                        Vec_WorldX(allIdx) = WorldXYZ.x;
                        Vec_WorldY(allIdx) = WorldXYZ.y;

                        Matrix_CameraXY(allIdx, 0) = 1.0;
                        Matrix_CameraXY(allIdx, 1) = CameraXY.x;
                        Matrix_CameraXY(allIdx, 2) = CameraXY.x * CameraXY.x;
                        Matrix_CameraXY(allIdx, 3) = CameraXY.y;
                        Matrix_CameraXY(allIdx, 4) = CameraXY.y * CameraXY.y;
                        Matrix_CameraXY(allIdx, 5) = CameraXY.x * CameraXY.y;

                        allIdx++;
                    }
                }

                VectorXd CoefficientsX = SolveLeastSquares(Matrix_CameraXY, Vec_WorldX);
                VectorXd CoefficientsY = SolveLeastSquares(Matrix_CameraXY, Vec_WorldY);

                ThisPinholeReverse.a0 = CoefficientsX(0); ThisPinholeReverse.b0 = CoefficientsY(0);
                ThisPinholeReverse.ax = CoefficientsX(1); ThisPinholeReverse.bx = CoefficientsY(1);
                ThisPinholeReverse.ax2 = CoefficientsX(2); ThisPinholeReverse.bx2 = CoefficientsY(2);
                ThisPinholeReverse.ay = CoefficientsX(3); ThisPinholeReverse.by = CoefficientsY(3);
                ThisPinholeReverse.ay2 = CoefficientsX(4); ThisPinholeReverse.by2 = CoefficientsY(4);
                ThisPinholeReverse.axy = CoefficientsX(5); ThisPinholeReverse.bxy = CoefficientsY(5);

                ThisPinholeReverse.zPos = zVal;

                CameraToWorldPinhole.push_back(ThisPinholeReverse);
            }

            CPvec[cam].PinholeReverse = CameraToWorldPinhole;
        }
    }

}

bool ReadCameraModelFile(vector<CameraParameters>& CPvec, RendererParameters& RP) {
    //This function reads a polynomial parameter file for camera calibration done with DaVis
    //(Use ConvertDavisXML_to_CalParamsFile.m to convert the DaVis XML into a readable file).
        //Input file has the following format:
        //Line 1 is ignored
        //Line 2: CameraModel Polynomial //To be implemented: Pinhole
        //Line 3: Header of the space-separated table (ignored)
        //Lines 4 onward: Table lines in following format:
        //Camera# Plane zPosition[mm] ox fx oy fy s0 t0 nx ny a0 as as2 as3 at at2 at3 ast ast2 as2t b0 bs bs2 bs3 bt bt2 bt3 bst bst2 bs2t

    ifstream fileRead(RP.CameraModelFileName, ifstream::in);
    if (!fileRead) {
        printf("Unable to open input camera model file!");
        return false;
    }
    string currentLine;
    int lineNumber = 0;
    while (getline(fileRead, currentLine))
    {
        //Goes through the file, line by line.
        vector<string> words = split(currentLine, ' '); //Splits string into its "words"

        //printf(">>>line #%d: ", lineNumber + 1); //Prints out line for debugging purposes
        //cout << currentLine << ">>>" << endl; //Prints out line for debugging purposes

        if (lineNumber == 0 || lineNumber == 2) {
            //ignore these lines (header and file description)
        }
        else if (lineNumber == 1) {
            //Makes sure the camera model is right
            if (words[1].compare("Polynomial") == 0) {
                RP.CameraModel = CAM_MODEL_POLYNOMIAL;
                printf("RendererParameters.CameraModel = CAM_MODEL_POLYNOMIAL.\n");
            }
            else if (words[1].compare("Pinhole") == 0) {
                RP.CameraModel = CAM_MODEL_PINHOLE;
                printf("RendererParameters.CameraModel = CAM_MODEL_PINHOLE.\n");
            }
            else {
                //it isn't polynomial or pinhole
                printf("!!!line #2 MUST read     CameraModel Polynomial."); //Prints out line for debugging purposes
                return false;
            }
        }
        else {
            if (RP.CameraModel == CAM_MODEL_POLYNOMIAL) {
                int cam = stoi(words[0]) - 1;
                int plane = stoi(words[1]);

                //Finds if there is a camera matching the index
                if (cam >= 0 && cam < CPvec.size() && words.size() > 30) {
                    //Assumes planes are in order, so we won't use the plane value
                    PolynomialParameters ThisPlane;

                    ThisPlane.zPosition = stod(words[2]);
                    ThisPlane.ox = stod(words[3]);
                    ThisPlane.fx = stod(words[4]);
                    ThisPlane.oy = stod(words[5]);
                    ThisPlane.fy = stod(words[6]);
                    ThisPlane.s0 = stod(words[7]);
                    ThisPlane.t0 = stod(words[8]);
                    ThisPlane.nx = stod(words[9]);
                    ThisPlane.ny = stod(words[10]);
                    ThisPlane.a0 = stod(words[11]);
                    ThisPlane.as = stod(words[12]);
                    ThisPlane.as2 = stod(words[13]);
                    ThisPlane.as3 = stod(words[14]);
                    ThisPlane.at = stod(words[15]);
                    ThisPlane.at2 = stod(words[16]);
                    ThisPlane.at3 = stod(words[17]);
                    ThisPlane.ast = stod(words[18]);
                    ThisPlane.ast2 = stod(words[19]);
                    ThisPlane.as2t = stod(words[20]);
                    ThisPlane.b0 = stod(words[21]);
                    ThisPlane.bs = stod(words[22]);
                    ThisPlane.bs2 = stod(words[23]);
                    ThisPlane.bs3 = stod(words[24]);
                    ThisPlane.bt = stod(words[25]);
                    ThisPlane.bt2 = stod(words[26]);
                    ThisPlane.bt3 = stod(words[27]);
                    ThisPlane.bst = stod(words[28]);
                    ThisPlane.bst2 = stod(words[29]);
                    ThisPlane.bs2t = stod(words[30]);

                    CPvec[cam].PlanesWC.push_back(ThisPlane);
                }
                else {
                    printf("!!!line #%d: Ignoring line; camera number (%d) should be between 1 and %d", lineNumber + 1, cam, CPvec.size()); //Prints out line for debugging purposes
                }
            }
            else if (RP.CameraModel == CAM_MODEL_PINHOLE) {
                int cam = stoi(words[0]) - 1;

                //Finds if there is a camera matching the index
                if (cam >= 0 && cam < CPvec.size() && words.size() > 15) {
                    PinholeParameters ThisPlane;

                    ThisPlane.rx = stod(words[1]);
                    ThisPlane.ry = stod(words[2]);
                    ThisPlane.rz = stod(words[3]);
                    ThisPlane.tx = stod(words[4]);
                    ThisPlane.ty = stod(words[5]);
                    ThisPlane.tz = stod(words[6]);
                    ThisPlane.fx = stod(words[7]);
                    ThisPlane.fy = stod(words[8]);
                    ThisPlane.spx = stod(words[9]);
                    ThisPlane.x0 = stod(words[10]);
                    ThisPlane.y0 = stod(words[11]);
                    ThisPlane.k1 = stod(words[12]);
                    ThisPlane.k2 = stod(words[13]);
                    ThisPlane.p1 = stod(words[14]);
                    ThisPlane.p2 = stod(words[15]);

                    CPvec[cam].PinholeModel = ThisPlane;
                }
            }
        }
        lineNumber++;
    }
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
            }else if (words[0].compare("RP_Blur") == 0){
                printf("Parameter 'RP_Blur' identified. \n");
                if (words.size()>=2){
                    RP.VolumeBlur = stof(words[1]);
                    printf("RendererParameters.VolumeBlur = %f.\n", RP.VolumeBlur);
                }else{
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_TomographyAlgorithm") == 0) {
                printf("Parameter 'RP_TomographyAlgorithm' identified. \n");
                if (words.size() >= 2) {
                    if (words[1].compare("ART") == 0) {
                        RP.TomographyAlgorithm = ART;
                        printf("RendererParameters.TomographyAlgorithm = ART.\n");
                    }else if (words[1].compare("MART") == 0) {
                        RP.TomographyAlgorithm = MART;
                        printf("RendererParameters.TomographyAlgorithm = MART.\n");
                    }else {
                        RP.TomographyAlgorithm = ART; //Defaults to ART
                        printf("Invalid parameter. Defaulting to RendererParameters.TomographyAlgorithm = ART.\n");
                        printf("Valid values are: ART or MART\n");
                    }                    
                }
                else {
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_PixelOrder") == 0) {
                printf("Parameter 'RP_PixelOrder' identified. \n");
                if (words.size() >= 2) {
                    if (words[1].compare("BRIGHTNESS") == 0) {
                        RP.PixelOrder = PXORDER_BRIGHTNESS;
                        printf("RendererParameters.PixelOrder = BRIGHTNESS.\n");
                    }
                    else if (words[1].compare("RANDOM") == 0) {
                        RP.PixelOrder = PXORDER_RANDOM;
                        printf("RendererParameters.PixelOrder = RANDOM.\n");
                    }
                    else if (words[1].compare("RASTER") == 0) {
                        RP.PixelOrder = PXORDER_RASTER; //Defaults to RASTER
                        printf("RendererParameters.PixelOrder = RASTER.\n");
                    }
                    else{
                        RP.PixelOrder = PXORDER_BRIGHTNESS; //Defaults to BRIGHTNESS
                        printf("Invalid parameter. Defaulting to RendererParameters.PixelOrder = BRIGHTNESS.\n");
                        printf("Valid values are: BRIGHTNESS, RANDOM or RASTER\n");
                    }
                }
                else {
                    printf("Error in line #%d: Not enough arguments (1 argument required). \n", lineNumber);
                }
            }else if (words[0].compare("RP_CameraModel") == 0) {
                printf("Parameter 'RP_CameraModel' identified. \n");
                if (words.size() >= 2) {
                    if (words[1].compare("RAYTRACE") == 0) {
                        RP.CameraModel = CAM_MODEL_RAYTRACE;
                        printf("RendererParameters.CameraModel = CAM_MODEL_RAYTRACE.\n");
                    }
                    else if (words[1].compare("MODELFILE") == 0) {
                        RP.CameraModelFileName = words[2];
                        printf("Using CameraModel = MODELFILE. \n RendererParameters.CameraModelFileName = %s\n", RP.CameraModelFileName.c_str());

                        printf("Attempting to read camera model file...");
                        if (ReadCameraModelFile(CPvec, RP)) {
                            printf("Camera Model File Successfully Read.\n");
                        }
                        else {
                            printf("Error Reading Camera Model File. Aborting!\n");
                            abort();
                        }
                    }
                    else {
                        RP.CameraModel = CAM_MODEL_RAYTRACE; //Defaults to CAM_MODEL_RAYTRACE
                        printf("Invalid parameter. Defaulting to RendererParameters.CameraModel = CAM_MODEL_RAYTRACE.\n");
                        printf("Valid values are: RAYTRACE or MODELFILE XX\n");
                    }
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
            }else if (words[0].compare("RP_BoxOrigin") == 0) {
                printf("Parameter 'RP_BoxOrigin' identified. \n");
                if (words.size() == 2) {
                    RP.BoxOrigin = { stod(words[1]), stod(words[1]) , stod(words[1]) };
                    printf("RendererParameters.BoxOrigin = [%f, %f, %f].\n", RP.BoxOrigin.x, RP.BoxOrigin.y, RP.BoxOrigin.z);
                }
                else if (words.size() >= 4) {
                    RP.BoxOrigin = { stod(words[1]), stod(words[2]) , stod(words[3]) };
                    printf("RendererParameters.BoxOrigin = [%f, %f, %f].\n", RP.BoxOrigin.x, RP.BoxOrigin.y, RP.BoxOrigin.z);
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
        Coord = (((float) i + 0.5f) / RP->BoxGridPoints.x - 0.5f) * RP->BoxSize.x + RP->BoxOrigin.x;
        //Flips endianness
        CoordListX[i] = ReverseFloat(Coord);
    }
    for (int i = 0; i < RP->BoxGridPoints.y; i++) {
        Coord = (((float)i + 0.5f) / RP->BoxGridPoints.y - 0.5f) * RP->BoxSize.y + RP->BoxOrigin.y;
        //Flips endianness
        CoordListY[i] = ReverseFloat(Coord);
    }
    for (int i = 0; i < RP->BoxGridPoints.z; i++) {
        Coord = (((float)i + 0.5f) / RP->BoxGridPoints.z - 0.5f) * RP->BoxSize.z + RP->BoxOrigin.z;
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
    bool inX = (Coords.x < (RP->BoxOrigin.x + RP->BoxSize.x / 2)) && (Coords.x > (RP->BoxOrigin.x - RP->BoxSize.x / 2));
    bool inY = (Coords.y < (RP->BoxOrigin.y + RP->BoxSize.y / 2)) && (Coords.y > (RP->BoxOrigin.y - RP->BoxSize.y / 2));
    bool inZ = (Coords.z < (RP->BoxOrigin.z + RP->BoxSize.z / 2)) && (Coords.z > (RP->BoxOrigin.z - RP->BoxSize.z / 2));
    return (inX && inY && inZ);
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
    x1 = max(0.0f, x1); y1 = max(0.0f, y1); z1 = max(0.0f, z1);
    x0 = min((float)RP->BoxGridPoints.x - 1, x0); y0 = min((float)RP->BoxGridPoints.y - 1, y0); z0 = min((float)RP->BoxGridPoints.z - 1, z0);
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
    //Generates a pixel schedule and sorts the pixels as specified by RP_PixelOrder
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

    if (RP->PixelOrder == PXORDER_BRIGHTNESS) {
        //Sorts the list by brightness
        std::sort(PixelList.begin(), PixelList.end(), comparePixelBrightness);
    }
    else if (RP->PixelOrder == PXORDER_RANDOM) {
        //Shuffles the list
        auto rng = std::default_random_engine{};
        std::shuffle(std::begin(PixelList), std::end(PixelList), rng);
    }
    else {
        //Do nothing, simply raster cameras
    }


    #pragma omp parallel //================================================================
    {
        long sz = PixelList.size();
        int num_threads = omp_get_max_threads();
        #pragma omp for schedule(static, num_threads) //================================================================
        for (int PixelIndex = 0; PixelIndex < PixelList.size(); PixelIndex++) {
        //for (int PixelIndex = 0; PixelIndex < 1000; PixelIndex++) {
            //Goes through each pixel for the tomography reconstruction algorithm
            float pixelIntensity = PixelList[PixelIndex].Intensity;
            int xPixel = PixelList[PixelIndex].x;
            int yPixel = PixelList[PixelIndex].y;
            int camera = PixelList[PixelIndex].cam;

            if (PixelIndex % 100000 == 0) {
                float pixelPct = 100 * PixelIndex / PixelList.size();
                string TomoAlgo;
                if (RP->TomographyAlgorithm == ART) {
                    TomoAlgo = "ART";
                }
                else if (RP->TomographyAlgorithm == MART) {
                    TomoAlgo = "MART";
                }
                printf("Frame %d; %s Iteration %d: Projecting Pixel %d/%d (%0.2f %%) - Camera=%d, I=%f \n", RP->CurrentFrame, TomoAlgo, RP->TomographyIteration + 1, PixelIndex, PixelList.size(), pixelPct, camera, pixelIntensity);
            }

            CameraParameters CP = CP_Vector[camera];

            if (RP->CameraModel == CAM_MODEL_RAYTRACE) {
                //Performs tomography using the inverse raytracing model (similar to the original raytracer used to generate the images)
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

                double3 BoxMin = { RP->BoxOrigin.x - RP->BoxSize.x / 2, RP->BoxOrigin.y - RP->BoxSize.y / 2, RP->BoxOrigin.z - RP->BoxSize.z / 2 };
                double3 BoxMax = { RP->BoxOrigin.x + RP->BoxSize.x / 2, RP->BoxOrigin.y + RP->BoxSize.y / 2, RP->BoxOrigin.z + RP->BoxSize.z / 2 };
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
                            normalizedCenterCoord = { (float)((rayPosition_R.x - RP->BoxOrigin.x) / RP->BoxSize.x + 0.5), (float)((rayPosition_R.y - RP->BoxOrigin.y) / RP->BoxSize.y + 0.5), (float)((rayPosition_R.z - RP->BoxOrigin.z) / RP->BoxSize.z + 0.5) };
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
            else if (RP->CameraModel == CAM_MODEL_POLYNOMIAL || RP->CameraModel == CAM_MODEL_PINHOLE) {
                //Performs tomography using the pinhole or polynomial camera calibration model.
                coeffList CL;
                float emission_val;
                float IntensityIntegrator = 0.0f;
                float Norm2_Coefficients = 0.0f;
                float Max_Coefficient = 0.0f;
                for (int round = 0; round < 2; round++) {
                    for (int zIdx = 0; zIdx < RP->BoxGridPoints.z; zIdx++) {
                        float zNorm = (float)zIdx / ((float)RP->BoxGridPoints.z - 1.0f);
                        //float zWorld = (float) ((zNorm - 0.5) * RP->BoxSize.z + RP->BoxOrigin.z);

                        double2 XYworld;

                        if (RP->CameraModel == CAM_MODEL_POLYNOMIAL) {
                            PolynomialParametersReverse ThisPlane = CP.PlanesCW[zIdx]; //Polynomial model to convert pixel coordinates to world coords
                            double2 XYcamera = { (double)xPixel, (double)yPixel };
                            XYworld = PolynomialCameraToWorld(XYcamera, ThisPlane);
                        }
                        else if (RP->CameraModel == CAM_MODEL_PINHOLE) {
                            PinholeParametersReverse ThisPlane = CP.PinholeReverse[zIdx]; //Pinhole model to convert pixel coordinates to world coords
                            double2 XYcamera = { (double)xPixel, (double)yPixel };
                            XYworld = PinholeCameraToWorld(XYcamera, ThisPlane);
                        }

                        //Gets emission values from box
                        float3 normalizedCenterCoord;
                        float xNorm =  (((float) XYworld.x - (float) RP->BoxOrigin.x) / (float) RP->BoxSize.x) + 0.5;
                        float yNorm = (((float)XYworld.y - (float)RP->BoxOrigin.y) / (float)RP->BoxSize.y) + 0.5;
                        normalizedCenterCoord = {xNorm, yNorm, zNorm};
                        
                        if (normalizedCenterCoord.x >= 0.0 && normalizedCenterCoord.x <1.0 && normalizedCenterCoord.y >= 0.0 && normalizedCenterCoord.y < 1.0) {
                            //Only does anything if the ray falls inside of the box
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

                                        long long totalGridPoints = RP->BoxGridPoints.x * RP->BoxGridPoints.y * RP->BoxGridPoints.z;
                                        if (CL.indices[ii] >=0 && CL.indices[ii] < totalGridPoints) {
                                            boxEmission[CL.indices[ii]] += correction;
                                            if (boxEmission[CL.indices[ii]] < 0.0f) {
                                                boxEmission[CL.indices[ii]] = 0.0f; //only allows positive emission
                                            }
                                            ii++;
                                        }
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
                                            long long totalGridPoints = RP->BoxGridPoints.x * RP->BoxGridPoints.y * RP->BoxGridPoints.z;
                                            if (CL.indices[ii] >= 0 && CL.indices[ii] < totalGridPoints) {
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
                            }
                        }
                    }
                }
            }
        }
    }

    return;
}

void blurVolume(float* boxEmission, float* boxEmissionBlurred, RendererParameters* RP) {
    //This function blurs the volume with a given standard deviation 
    
    long long GPx = (long long)RP->BoxGridPoints.x; //Need to convert everything to long long because the indices will start skipping as floating points
    long long GPy = (long long)RP->BoxGridPoints.y;
    long long GPz = (long long)RP->BoxGridPoints.z;
    long long boxArraySize = GPx * GPy * GPz;
    
    long long searchRadius = (long long) (ceil(RP->VolumeBlur * 2)); //Radius to search in order to blur (2 std dev)
    //Precomputes Gaussian Weights
    long long GaussSize = (searchRadius * 2 + 1);
    //float* GaussWeights = new float[GaussSize * GaussSize * GaussSize];
    float* GaussWeights = (float*) malloc(GaussSize * GaussSize * GaussSize * sizeof(float));

    for (long long xN = -searchRadius; xN < (searchRadius + 1); xN++) {
        for (long long yN = -searchRadius; yN < (searchRadius + 1); yN++) {
            for (long long zN = -searchRadius; zN < (searchRadius + 1); zN++) {
                float GaussWeightX = exp(-0.5f * (float)xN / (float)searchRadius);
                float GaussWeightY = exp(-0.5f * (float)yN / (float)searchRadius);
                float GaussWeightZ = exp(-0.5f * (float)zN / (float)searchRadius);

                long long xI = xN + searchRadius;
                long long yI = yN + searchRadius;
                long long zI = zN + searchRadius;

                GaussWeights[xI + yI * GaussSize + zI * GaussSize * GaussSize] = GaussWeightX * GaussWeightY * GaussWeightZ;
            }
        }
    }


    //Now starts the blur
    omp_set_num_threads(omp_get_max_threads());
#pragma omp parallel for collapse(3) //<<<<<<<<=============================================
    for (int xIdx = 0; xIdx < RP->BoxGridPoints.x; xIdx++) {
        for (int yIdx = 0; yIdx < RP->BoxGridPoints.y; yIdx++) {
            for (int zIdx = 0; zIdx < RP->BoxGridPoints.z; zIdx++) {
                long long thisIdx = ((long long)xIdx + (long long)yIdx * GPx + (long long)zIdx * GPx * GPy);

                float Accumulator = 0.0f;
                float TotalWeight = 0.0f;

                //Inner loop to consider neighbor voxels
                for (long long xN = -searchRadius; xN < (searchRadius + 1); xN++) {
                    for (long long yN = -searchRadius; yN < (searchRadius + 1); yN++) {
                        for (long long zN = -searchRadius; zN < (searchRadius + 1); zN++) {
                            if (((xIdx + xN) >= 0) && ((xIdx + xN) < RP->BoxGridPoints.x)
                                && ((yIdx + yN) >= 0) && ((yIdx + yN) < RP->BoxGridPoints.y)
                                && ((zIdx + zN) >= 0) && ((zIdx + zN) < RP->BoxGridPoints.z)) {

                                long long blurIdx = (long long)((xIdx + xN) + (yIdx + yN) * GPx + (zIdx + zN) * GPx * GPy);

                                long long xI = xN + searchRadius;
                                long long yI = yN + searchRadius;
                                long long zI = zN + searchRadius;
                                float GaussWeight = GaussWeights[xI + yI * GaussSize + zI * GaussSize * GaussSize];

                                Accumulator += GaussWeight * boxEmission[blurIdx];
                                TotalWeight += GaussWeight;
                            }
                        }
                    }
                }

                if (thisIdx <= boxArraySize && thisIdx >= 0) {
                    boxEmissionBlurred[thisIdx] = Accumulator / TotalWeight;
                }
            }
        }
    }

   memcpy(boxEmission, boxEmissionBlurred, boxArraySize * sizeof(float));

   free(GaussWeights);

    //Copies the values back to the Emission field
/*#pragma omp parallel for collapse(3)
    for (int xIdx = 0; xIdx < RP->BoxGridPoints.x; xIdx++) {
        for (int yIdx = 0; yIdx < RP->BoxGridPoints.y; yIdx++) {
            for (int zIdx = 0; zIdx < RP->BoxGridPoints.z; zIdx++) {
                long long thisIdx = ((long long)xIdx + (long long)yIdx * GPx + (long long)zIdx * GPx * GPy);
                if (thisIdx <= boxArraySize && thisIdx >= 0) {
                    boxEmission[thisIdx] = boxEmissionBlurred[thisIdx];
                }
            }
        }
    }*/
}
#pragma endregion



int main() {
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

    //If the camera model is a polynomial then precomputes the inverse (Camera-to-world) function for every z position in the volume
    clock_t t0, t;
    if (RenderConfig.CameraModel == CAM_MODEL_POLYNOMIAL || RenderConfig.CameraModel == CAM_MODEL_PINHOLE) {
        t0 = clock();
        PrecomputeCameraToWorldFunction(CameraConfigVector, RenderConfig);
        t = clock() - t0;
        double time_cam = ((double)t) / CLOCKS_PER_SEC; // in seconds
        printf("Precomputed Camera to World function - Time: %f s\n", time_cam);
    }

    //Defines the size of the grid step for integration
    RenderConfig.GridDelta.x = RenderConfig.BoxSize.x / RenderConfig.BoxGridPoints.x;
    RenderConfig.GridDelta.y = RenderConfig.BoxSize.y / RenderConfig.BoxGridPoints.y;
    RenderConfig.GridDelta.z = RenderConfig.BoxSize.z / RenderConfig.BoxGridPoints.z;
    if (RenderConfig.CameraModel == CAM_MODEL_RAYTRACE) {
        RenderConfig.StepSize = min(min(RenderConfig.BoxSize.x / (RenderConfig.BoxGridPoints.x * 2), RenderConfig.BoxSize.y / (RenderConfig.BoxGridPoints.y * 2)), RenderConfig.BoxSize.z / (RenderConfig.BoxGridPoints.z * 2));
    }
    else if (RenderConfig.CameraModel == CAM_MODEL_POLYNOMIAL || RenderConfig.CameraModel == CAM_MODEL_PINHOLE) {
        RenderConfig.StepSize = RenderConfig.GridDelta.z;
    }

    t0 = clock();
    printf("Allocating CPU Memory...\n");
    
    // Allocate CPU memory 
    long long boxArraySize = (long long) RenderConfig.BoxGridPoints.x * (long long)RenderConfig.BoxGridPoints.y * (long long)RenderConfig.BoxGridPoints.z;
    float* boxEmission = (float*) malloc(boxArraySize*sizeof(float));
    float* boxEmissionTempBlur = (float*)malloc(boxArraySize * sizeof(float));


    int Integrator_Mode = EmissionOnly; 
    //int Integrator_Mode = EmissionAndRefractionRK4;     
                
    int Tomography_Algorithm = RenderConfig.TomographyAlgorithm; 
    
    printf("Total Number of Cameras: %d\n", CameraConfigVector.size());

    for (int currentFrame = 0; currentFrame < RenderConfig.NumberOfFrames; currentFrame++) {
        //Does a tomographic reconstruction for each frame group.
        RenderConfig.CurrentFrame = currentFrame;

        printf("========================LOADING CAMERA IMAGES TO MEMORY...============================\n");
        vector <ImageContainer> allViews;
        for (int currentCamera = 0; currentCamera < CameraConfigVector.size(); currentCamera++) {
            printf("=============Reading Camera Image %d =============\n", currentCamera);
            //Configure Camera
            CameraParameters CameraConfig;
            CameraConfig = CameraConfigVector[currentCamera]; //Assigns current camera view to this camera
            InitializeCameraRotationMatrix(CameraConfig);

            //Loads image
            string renderFile = RenderConfig.CameraFileName;
            CameraFileName(renderFile, currentCamera, currentFrame);

            try {
                //Tries to load the image if file exists.
                cimg_library::CImg<double> c_img(renderFile.c_str());
                if ((CameraConfig.ImageHeightPixels != c_img.height()) && (CameraConfig.ImageWidthPixels != c_img.width())) {
                    //Incorrect size
                    if (RenderConfig.CameraModel == CAM_MODEL_RAYTRACE) {
                        //Only throws this error if the camera calibration model is RAYTRACE
                        printf("The image size in the configuration file doesn't match the actual image size in the file. Using the actual image size: %d x %d \n", c_img.height(), c_img.width());
                    }
                    CameraConfigVector[currentCamera].ImageHeightPixels = c_img.height();
                    CameraConfigVector[currentCamera].ImageWidthPixels = c_img.width();
                }
                else {
                    printf("Successfully read image: %d x %d \n", c_img.height(), c_img.width());
                }
                //Saves image in memory
                ImageContainer ThisRender;
                ThisRender.Height = CameraConfig.ImageHeightPixels; ThisRender.Width = CameraConfig.ImageWidthPixels;
                ThisRender.Image.reserve(CameraConfig.ImageHeightPixels * CameraConfig.ImageWidthPixels);
                cimg_forXY(c_img, x, y) { ThisRender.Image.push_back(c_img(x, y)); }
                allViews.push_back(ThisRender);
            }
            catch (exception e) {
                //Must have failed to locate file or access it.
                printf(e.what());
                printf("\n");
                return 0;
            }
        }

        string Algo;
        if (Tomography_Algorithm == ART) {
            Algo = "ART";
        }
        else if (Tomography_Algorithm == MART) {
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

        for (int Iteration = 0; Iteration < RenderConfig.ReconstructionIterations; Iteration++) {

            printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~%s ITERATION %d~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n", Algo.c_str(), Iteration + 1);
            t0 = clock();
            RenderConfig.TomographyIteration = Iteration;
            traceRays_TomoReconstruction(boxEmission, allViews, &RenderConfig, CameraConfigVector, &Integrator_Mode, &Tomography_Algorithm);
            t = clock() - t0;
            double time_memory2 = ((double)t) / CLOCKS_PER_SEC; // in seconds
            printf("%s Algorithm - Raytracing OK - Time: %f s\n", Algo.c_str(), time_memory2);


            if (RenderConfig.VolumeBlur > 0.0) {
                //Performs blur on volume
                t0 = clock();
                blurVolume(boxEmission, boxEmissionTempBlur, &RenderConfig);
                t = clock() - t0;
                double time_memory2 = ((double)t) / CLOCKS_PER_SEC; // in seconds
                printf("%s Algorithm - Blur Volume OK - Time: %f s\n", Algo.c_str(), time_memory2);
            }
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
    
    //Clears the large variables from memory
    free(boxEmission);
    free(boxEmissionTempBlur);

    

    printf("==========================================================\n");
    printf("Done!\n");
    
    return 0;
}

