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
//R04: (2026, Claude Code) Rewrite on top of R03. See CHANGES.md for the full, justified list. Summary:
//     * CUDA projector (matched forward/back projection, race-free) with SART and SMART; ART and MART kept as
//       deterministic sequential CPU algorithms with de-duplicated system-matrix rows.
//     * Cell-centred grid convention shared with CUDA_Raytracer_R18 (see below).
//     * Every camera model is reduced to one straight ray per pixel. DaVis polynomial/pinhole models are inverted
//       exactly (Newton) at several z planes; polynomial calibration planes are sorted by z.
//     * Exact path lengths (oblique rays), images in absolute units (PFM) or scaled (RP_ImageScale), true Gaussian
//       blur between iterations, MLOS initialization, built-in quality metrics against a ground truth volume.
//     * FORWARD and ADJOINT_TEST modes for validation. No Eigen dependency.
//R04.1: Per-camera gains: CP_ImageGain, RP_GainEstimation NONE|MAX|REPROJECTION (CHANGES.md F7).
//
//Compile (no Visual Studio IDE; nvcc uses the MSVC command-line compiler cl.exe):
//  nvcc CUDA_Tomography_R04.cu -std=c++17 -O3 -arch=sm_86 -Xcompiler "-openmp,-wd4996,-EHsc" -o CudaTomography04
//Run:
//  CudaTomography04 [ConfigFile]      (default ConfigFile = Arguments.conf)
//
//=====================Grid convention (identical to CUDA_Raytracer_R18)=====================
//  Box centre O = RP_BoxOrigin, size L = RP_BoxSize, N = RP_BoxGridPoints voxels, spacing d = L/N.
//  Voxel (i,j,k) is a CELL centred at x_i = O.x - L.x/2 + (i+0.5)*d.x (same for y, z); linear index i + Nx*(j + Ny*k).
//  Values are trilinearly interpolated between cell centres and clamped to the edge voxel in the outer half voxel.
//  Projection of pixel p: b_p = integral of E along the pixel's ray inside the box (midpoint rule, step <= StepFraction*min(d)).
//  This is exactly the forward model of CUDA_Raytracer_R18 with a pinhole lens.
//============================================================================================
#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <random>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <omp.h>
#define cimg_display 0
#include "CImg.h"

using namespace std;

#define CUDA_CHECK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d in %s\n", cudaGetErrorString(err_), __FILE__, __LINE__, #call); \
    exit(EXIT_FAILURE); } } while (0)

#define MaxCameras 256 //Maximum number of cameras possible in the file

#define ART 0 //Flags to indicate the algorithm to use
#define SART 1
#define MART 2
#define SMART 3

#define PXORDER_BRIGHTNESS 0 //Flags to indicate the pixel scheduling (sequential ART/MART only)
#define PXORDER_RASTER 1
#define PXORDER_RANDOM 2

#define CAM_MODEL_RAYTRACE 0 //Flags to specify camera model
#define CAM_MODEL_POLYNOMIAL 1
#define CAM_MODEL_PINHOLE 2

#define MODE_RECONSTRUCT 0
#define MODE_FORWARD 1
#define MODE_ADJOINT_TEST 2

#define INIT_AUTO 0
#define INIT_UNIFORM 1
#define INIT_MLOS 2

#define MART_STANDARD 0
#define MART_LINEARIZED 1

#define GAIN_NONE 0         //only the user gains CP_ImageGain
#define GAIN_MAX 1          //each image normalized by its own maximum (or RP_GainPercentile), as R01 did
#define GAIN_REPROJECTION 2 //least-squares fit of each camera's image to its reprojection, refined every iteration

// ====================Structure Definitions================
//****note: all units are meters unless stated otherwise (DaVis calibrations use millimeters internally)****
#pragma region

struct PolynomialParameters {
    double zPosition; //z position in mm
    double ox; double fx; double oy; double fy;
    double s0; double t0; double nx; double ny;
    double a0; double as; double as2; double as3; double at; double at2; double at3; double ast; double ast2; double as2t; // Polynomial coefficients for x
    double b0; double bs; double bs2; double bs3; double bt; double bt2; double bt3; double bst; double bst2; double bs2t; // Polynomial coefficients for y
};//Structure to define the polynomial coefficients for a given Z plane

struct PinholeParameters {
    double rx; double ry; double rz;
    double tx; double ty; double tz;
    double fx; double fy; double spx; double x0; double y0;
    double k1; double k2; double p1; double p2;
};//Structure to define the pinhole calibration

struct CameraParameters {
    //1. Parameters for the raytracer-like camera model (identical to CUDA_Raytracer_R18, chief ray through the lens centre)
    int ImageWidthPixels = 1024;
    int ImageHeightPixels = 1024;
    bool SizeSpecified = false;
    double sensorWidth = 0.015; //Sensor width [m]
    double sensorHeight = 0.015; //Sensor height [m]
    double lensFnumber = 5.6; //Not used (chief-ray model); kept for config compatibility
    double lensZlocation = 0.115; //Distance from lens to camera sensor [m]
    double lensFocalLength = 0.105; //Not used by the chief ray; kept for config compatibility
    double cameraTarget[3] = {0, 0, 0};
    double cameraSensorPosition[3] = {1.25, 0.1, 0.4};
    double cameraRotationMatrix[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    //2. Polynomial fit camera model (World to Camera), planes sorted by z
    vector<PolynomialParameters> PlanesWC;
    //3. Pinhole fit camera model (World to Camera)
    PinholeParameters PinholeModel = {};
    bool PinholeDefined = false;
    //4. Relative sensitivity: the image of this camera is divided by its gain (R04.1)
    double ImageGain = 1.0;
};

struct TomoParameters {
    int NumberOfFrames = 1;
    int ReconstructionIterations = 1;
    int TomographyAlgorithm = SART;
    int PixelOrder = PXORDER_RASTER;
    int CameraModel = CAM_MODEL_RAYTRACE;
    string CameraModelFileName;
    double gammaRelaxationFactor = 1.0; //Relaxation factor
    double BoxSize[3] = {0.1, 0.1, 0.1}; //Size of the box [m]
    double BoxOrigin[3] = {0, 0, 0}; //Centre of the box [m]
    int BoxGridPoints[3] = {128, 128, 128};
    string BoxOutputFile = "Reconstruction_<Frame>.vtk";
    string CameraFileName = "Render_Camera_<Camera>_F<Frame>.pfm";
    double VolumeBlur = 0.0; //Gaussian standard deviation [voxels] of the smoothing applied between iterations
    bool BlurLastIteration = false;
    double ImageScale = 1.0; //Multiplies the pixel values (R03 used a fixed 1/256)
    double ImageThreshold = 0.0; //Pixel values (after scaling) below this are set to zero
    double StepFraction = 0.5; //Integration step as a fraction of the smallest voxel spacing
    int Initialization = INIT_AUTO;
    double InitialValue = 0.0; //0 = automatic
    bool SubsetsPerCamera = true; //SART/SMART: update after each camera (ordered subsets) or after all cameras
    int MARTVariant = MART_STANDARD;
    bool Positivity = true;
    string GroundTruthFile; //Optional: quality metrics against this volume
    int QualityPadding = 5; //Voxels discarded at each face when computing quality metrics
    string QualityLogFile = "Reconstruction_Quality.csv";
    bool SaveEveryIteration = false;
    bool SaveReprojections = false;
    int Mode = MODE_RECONSTRUCT;
    string ForwardVolumeFile;
    string ForwardOutputFile = "Forward_Camera_<Camera>.pfm";
    double PixelCenterOffset = 0.0; //Added to integer pixel indices for the DaVis models (0: pixel centres at integers)
    int RayFitPlanes = 5; //Number of z planes used to build the ray of a DaVis-calibrated pixel
    unsigned int RandomSeed = 1337;
    int GainEstimation = GAIN_NONE; //R04.1: per-camera intensity normalization
    double GainPercentile = 100.0; //GAIN_MAX: percentile of the pixels whose ray crosses the box (100 = maximum)
    int GainIterations = 0; //GAIN_REPROJECTION: re-estimate after iterations 1..GainIterations (0 = all but the last)
};

struct VolumeData {
    int dims[3] = {0, 0, 0};
    vector<float> Emission;
    vector<double> Coord[3];
};

struct Grid { //Device-side description of the reconstruction grid
    int n[3];
    float bmin[3];
    float invd[3];
    float step;
};

struct RaySet { //All pixel rays of all cameras (host side)
    vector<float4> entry; //entry point (x,y,z) and chord length w
    vector<float4> dir;   //unit direction
    vector<float> b;      //measured intensity divided by the camera gain (what the solver fits)
    vector<float> braw;   //measured intensity after RP_ImageScale and RP_ImageThreshold, before the gain
    vector<int> camOffset; //first ray of each camera (size nCam+1)
    vector<int> width, height;
};
#pragma endregion

// ====================Helper Functions================
#pragma region
string toLower(string s) { transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)tolower(c); }); return s; }
string trim(const string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"); if (a == string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n"); return s.substr(a, b - a + 1);
}
vector<string> splitWhitespace(const string& text) { vector<string> t; istringstream iss(text); string w; while (iss >> w) t.push_back(w); return t; }
string stripComment(const string& line) {
    string s = line; if (!s.empty() && s.back() == '\r') s.pop_back();
    string t = trim(s);
    if (t.rfind("#", 0) == 0 || t.rfind("//", 0) == 0) return "";
    for (size_t p = s.find("//"); p != string::npos; p = s.find("//", p + 2))
        if (p > 0 && (s[p - 1] == ' ' || s[p - 1] == '\t')) { s = s.substr(0, p); break; }
    return trim(s);
}
bool replaceAllCaseInsensitive(string& str, const string& from, const string& to) {
    bool found = false; string low = toLower(str), lowFrom = toLower(from);
    size_t pos = low.find(lowFrom);
    while (pos != string::npos) { str.replace(pos, from.length(), to); low.replace(pos, from.length(), to); found = true; pos = low.find(lowFrom, pos + to.length()); }
    return found;
}
string FileNameFor(string pattern, int camera, int frame) {
    replaceAllCaseInsensitive(pattern, "<Camera>", to_string(camera));
    replaceAllCaseInsensitive(pattern, "<Frame>", to_string(frame));
    return pattern;
}
bool iequals(const string& a, const string& b) { return toLower(a) == toLower(b); }
double nowSeconds() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

void InitializeCameraRotationMatrix(CameraParameters& CP) {
    //Identical to CUDA_Raytracer_R18 (column 2 = unit vector target->sensor; degenerate z-axis case handled)
    double b[3], n = 0;
    for (int i = 0; i < 3; i++) { b[i] = CP.cameraSensorPosition[i] - CP.cameraTarget[i]; n += b[i] * b[i]; }
    n = sqrt(n);
    if (n <= 0) { printf("Error: camera sensor position coincides with the target.\n"); exit(EXIT_FAILURE); }
    for (int i = 0; i < 3; i++) b[i] /= n;
    double den = b[0] * b[0] + b[1] * b[1];
    double (&R)[3][3] = CP.cameraRotationMatrix;
    if (den < 1e-12) { double s = b[2] > 0 ? 1 : -1; double M[3][3] = {{1,0,0},{0,s,0},{0,0,s}}; memcpy(R, M, sizeof(M)); return; }
    R[0][0] = 1 + b[0] * b[0] * (b[2] - 1) / den; R[0][1] = b[0] * b[1] * (b[2] - 1) / den; R[0][2] = b[0];
    R[1][0] = R[0][1]; R[1][1] = 1 + b[1] * b[1] * (b[2] - 1) / den; R[1][2] = b[1];
    R[2][0] = -b[0]; R[2][1] = -b[1]; R[2][2] = b[2];
}
#pragma endregion

// ====================Camera models (DaVis)================
#pragma region
PolynomialParameters InterpolatePolynomialParameters(const CameraParameters& Cam, double z_mm) {
    //R04: planes are sorted by z when read (R03 assumed ascending order; DaVis exports are descending, so R03 always
    //extrapolated from the first two planes -> 7-18 px reprojection error for the supplied calibration).
    const vector<PolynomialParameters>& P = Cam.PlanesWC;
    size_t n = P.size();
    size_t i1 = 1;
    while (i1 < n - 1 && P[i1].zPosition < z_mm) i1++;
    const PolynomialParameters& A = P[i1 - 1]; const PolynomialParameters& B = P[i1];
    double w = (z_mm - A.zPosition) / (B.zPosition - A.zPosition);
    PolynomialParameters R;
    const double* a = &A.zPosition; const double* b = &B.zPosition; double* r = &R.zPosition;
    for (size_t k = 0; k < sizeof(PolynomialParameters) / sizeof(double); k++) r[k] = a[k] + w * (b[k] - a[k]); //all fields are doubles
    R.zPosition = z_mm;
    return R;
}

void PolynomialWorldToCamera(double X, double Y, const PolynomialParameters& P, double& u, double& v) {
    //DaVis 3rd order polynomial (unchanged from R03). World in mm, result in pixels.
    double xPrime = (X - P.ox) / P.fx;
    double yPrime = (Y - P.oy) / P.fy;
    double s = 2 * (xPrime - P.s0) / P.nx;
    double t = 2 * (yPrime - P.t0) / P.ny;
    double dx = P.a0 + P.as * s + P.as2 * s * s + P.as3 * s * s * s + P.at * t + P.at2 * t * t + P.at3 * t * t * t + P.ast * s * t + P.ast2 * s * t * t + P.as2t * s * s * t;
    double dy = P.b0 + P.bs * s + P.bs2 * s * s + P.bs3 * s * s * s + P.bt * t + P.bt2 * t * t + P.bt3 * t * t * t + P.bst * s * t + P.bst2 * s * t * t + P.bs2t * s * s * t;
    u = xPrime - dx; v = yPrime - dy;
}

void PinholeWorldToCamera(double xw, double yw, double zw, const PinholeParameters& Pp, double& u, double& v) {
    //OpenCV-style pinhole with radial/tangential distortion as exported by DaVis (unchanged from R03). World in mm.
    double cx = cos(Pp.rx), sx = sin(Pp.rx), cy = cos(Pp.ry), sy = sin(Pp.ry), cz = cos(Pp.rz), sz = sin(Pp.rz);
    double xc = Pp.tx + zw * (sx * sz + cx * cz * sy) - yw * (cx * sz - cz * sx * sy) + xw * (cy * cz);
    double yc = Pp.ty + yw * (cx * cz + sx * sz * sy) - zw * (cz * sx - cx * sy * sz) + xw * (cy * sz);
    double zc = Pp.tz + zw * (cx * cy) - xw * (sy) + yw * (cy * sx);
    double xP = xc / zc, yP = yc / zc, r2 = xP * xP + yP * yP;
    double xPP = xP * (1 + Pp.k1 * r2 + Pp.k2 * r2 * r2) + 2 * xP * yP * Pp.p1 + (r2 + 2 * xP * xP) * Pp.p2;
    double yPP = yP * (1 + Pp.k1 * r2 + Pp.k2 * r2 * r2) + 2 * xP * yP * Pp.p2 + (r2 + 2 * yP * yP) * Pp.p1;
    u = (xPP * Pp.fx) / Pp.spx + Pp.x0;
    v = (yPP * Pp.fy) / Pp.spx + Pp.y0;
}

struct PlaneModel { //forward model at one z plane (polynomial coefficients pre-interpolated)
    int model; double z_mm; PolynomialParameters poly; const PinholeParameters* pin;
    void project(double X, double Y, double& u, double& v) const {
        if (model == CAM_MODEL_POLYNOMIAL) PolynomialWorldToCamera(X, Y, poly, u, v);
        else PinholeWorldToCamera(X, Y, z_mm, *pin, u, v);
    }
};

bool InvertAtPlane(const PlaneModel& M, double u, double v, double& X, double& Y) {
    //R04: exact inversion (Newton with a central-difference Jacobian) of the forward model at this plane.
    //Replaces R03's 3rd/2nd-order least-squares inverse fitted on only 16 points.
    for (int it = 0; it < 60; it++) {
        double u0, v0; M.project(X, Y, u0, v0);
        double ru = u0 - u, rv = v0 - v;
        if (!isfinite(ru) || !isfinite(rv)) return false;
        if (fabs(ru) < 1e-7 && fabs(rv) < 1e-7) return true;
        const double h = 1e-3; //mm
        double ua, va, ub, vb, uc, vc, ud, vd;
        M.project(X + h, Y, ua, va); M.project(X - h, Y, ub, vb); M.project(X, Y + h, uc, vc); M.project(X, Y - h, ud, vd);
        double J00 = (ua - ub) / (2 * h), J10 = (va - vb) / (2 * h), J01 = (uc - ud) / (2 * h), J11 = (vc - vd) / (2 * h);
        double det = J00 * J11 - J01 * J10;
        if (fabs(det) < 1e-300) return false;
        double dX = (J11 * ru - J01 * rv) / det, dY = (-J10 * ru + J00 * rv) / det;
        double lim = 50.0; //mm, damping of huge steps
        double sc = max(1.0, max(fabs(dX), fabs(dY)) / lim);
        X -= dX / sc; Y -= dY / sc;
    }
    return false;
}
#pragma endregion

// ====================Input files================
#pragma region
bool ReadCameraModelFile(vector<CameraParameters>& CPvec, TomoParameters& RP) {
    //Reads the camera model file produced by ConvertDavisXML_to_CalParamsFile.m
    //Line 1 ignored; line 2 'CameraModel Polynomial|Pinhole'; line 3 header; then one line per camera (pinhole) or per
    //camera and plane (polynomial). Camera numbers are 1-based in the file.
    ifstream f(RP.CameraModelFileName);
    if (!f) { printf("Unable to open camera model file '%s'!\n", RP.CameraModelFileName.c_str()); return false; }
    string line; int lineNumber = 0;
    while (getline(f, line)) {
        lineNumber++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vector<string> w = splitWhitespace(line);
        if (lineNumber == 1 || lineNumber == 3 || w.empty()) continue;
        if (lineNumber == 2) {
            if (w.size() >= 2 && iequals(w[1], "Polynomial")) RP.CameraModel = CAM_MODEL_POLYNOMIAL;
            else if (w.size() >= 2 && iequals(w[1], "Pinhole")) RP.CameraModel = CAM_MODEL_PINHOLE;
            else { printf("Line 2 of the camera model file must read 'CameraModel Polynomial' or 'CameraModel Pinhole'.\n"); return false; }
            continue;
        }
        try {
            int cam = stoi(w[0]) - 1;
            if (cam < 0 || cam >= (int)CPvec.size()) { printf("Camera model file line %d: camera %d not in 1..%zu, ignored.\n", lineNumber, cam + 1, CPvec.size()); continue; }
            if (RP.CameraModel == CAM_MODEL_POLYNOMIAL) {
                if (w.size() < 31) { printf("Camera model file line %d: expected 31 values.\n", lineNumber); return false; }
                PolynomialParameters P; double* p = &P.zPosition;
                for (int k = 0; k < 29; k++) p[k] = stod(w[2 + k]); //zPosition ... bs2t (29 doubles)
                CPvec[cam].PlanesWC.push_back(P);
            } else {
                if (w.size() < 16) { printf("Camera model file line %d: expected 16 values.\n", lineNumber); return false; }
                PinholeParameters P; double* p = &P.rx;
                for (int k = 0; k < 15; k++) p[k] = stod(w[1 + k]);
                CPvec[cam].PinholeModel = P; CPvec[cam].PinholeDefined = true;
            }
        } catch (const exception& e) { printf("Camera model file line %d: parse error (%s).\n", lineNumber, e.what()); return false; }
    }
    for (size_t c = 0; c < CPvec.size(); c++) {
        if (RP.CameraModel == CAM_MODEL_POLYNOMIAL) {
            auto& P = CPvec[c].PlanesWC;
            if (P.size() < 2) { printf("Camera %zu needs at least 2 calibration planes (has %zu).\n", c + 1, P.size()); return false; }
            sort(P.begin(), P.end(), [](const PolynomialParameters& a, const PolynomialParameters& b) { return a.zPosition < b.zPosition; });
            printf("Camera %zu: %zu calibration planes, z = %.3f ... %.3f mm (sorted)\n", c + 1, P.size(), P.front().zPosition, P.back().zPosition);
        } else if (!CPvec[c].PinholeDefined) { printf("Camera %zu has no pinhole parameters.\n", c + 1); return false; }
    }
    return true;
}

bool ParseInputParameterFile(const string& fileName, vector<CameraParameters>& CPvec, TomoParameters& RP) {
    //Same parameter names as R03 (plus new ones). Comments ('//', '#'), blank lines, tabs and CRLF are accepted.
    ifstream f(fileName);
    if (!f) { printf("Unable to open input file '%s'!\n", fileName.c_str()); return false; }
    string raw; int lineNumber = 0; bool header = false;
    string modelFile;
    while (getline(f, raw)) {
        lineNumber++;
        string line = stripComment(raw);
        if (line.empty()) continue;
        vector<string> w = splitWhitespace(line);
        printf("===line #%d: %s===\n", lineNumber, line.c_str());
        auto rest = [&](const string& key) { return trim(line.substr(line.find(key) + key.size())); };
        try {
            if (!header) {
                if (w[0] != "Glowbox_CameraCount" || w.size() < 2) { printf("First line must be 'Glowbox_CameraCount YY'.\n"); return false; }
                int n = stoi(w[1]);
                if (n <= 0 || n > MaxCameras) { printf("Camera count must be 1..%d.\n", MaxCameras); return false; }
                CPvec.assign(n, CameraParameters()); header = true; continue;
            }
            const string& k = w[0];
            if (k.rfind("CP_", 0) == 0) {
                if (w.size() < 3) { printf("Line %d: not enough arguments.\n", lineNumber); continue; }
                int c = stoi(w[1]);
                if (c < 0 || c >= (int)CPvec.size()) { printf("Line %d: camera index %d out of range.\n", lineNumber, c); continue; }
                CameraParameters& C = CPvec[c];
                if (k == "CP_ImageWidthPixels") { C.ImageWidthPixels = stoi(w[2]); C.SizeSpecified = true; }
                else if (k == "CP_ImageHeightPixels") { C.ImageHeightPixels = stoi(w[2]); C.SizeSpecified = true; }
                else if (k == "CP_sensorWidth") C.sensorWidth = stod(w[2]);
                else if (k == "CP_sensorHeight") C.sensorHeight = stod(w[2]);
                else if (k == "CP_lensFnumber") C.lensFnumber = stod(w[2]);
                else if (k == "CP_lensZlocation") C.lensZlocation = stod(w[2]);
                else if (k == "CP_lensFocalLength") C.lensFocalLength = stod(w[2]);
                else if (k == "CP_ImageGain") { C.ImageGain = stod(w[2]); if (C.ImageGain <= 0) { printf("Line %d: gain must be > 0; using 1.\n", lineNumber); C.ImageGain = 1.0; } }
                else if ((k == "CP_cameraTarget" || k == "CP_cameraSensorPosition") && w.size() >= 5) {
                    double* dst = (k == "CP_cameraTarget") ? C.cameraTarget : C.cameraSensorPosition;
                    for (int i = 0; i < 3; i++) dst[i] = stod(w[2 + i]);
                } else printf("Line %d: parameter not recognized.\n", lineNumber);
                continue;
            }
            auto setChoice = [&](const vector<pair<string, int>>& opts, int& dst) {
                for (auto& o : opts) if (w.size() >= 2 && iequals(w[1], o.first)) { dst = o.second; return; }
                printf("Line %d: invalid value. Valid values:", lineNumber); for (auto& o : opts) printf(" %s", o.first.c_str()); printf("\n");
            };
            auto read3 = [&](double* dst) {
                if (w.size() == 2) { for (int i = 0; i < 3; i++) dst[i] = stod(w[1]); }
                else if (w.size() >= 4) { for (int i = 0; i < 3; i++) dst[i] = stod(w[1 + i]); }
                else printf("Line %d: provide 1 or 3 values.\n", lineNumber);
            };
            if (k == "Glowbox_FrameCount") RP.NumberOfFrames = stoi(w.at(1));
            else if (k == "RP_ReconstructionIterations") RP.ReconstructionIterations = stoi(w.at(1));
            else if (k == "RP_TomographyAlgorithm") setChoice({{"ART", ART}, {"SART", SART}, {"MART", MART}, {"SMART", SMART}}, RP.TomographyAlgorithm);
            else if (k == "RP_PixelOrder") setChoice({{"BRIGHTNESS", PXORDER_BRIGHTNESS}, {"RASTER", PXORDER_RASTER}, {"RANDOM", PXORDER_RANDOM}}, RP.PixelOrder);
            else if (k == "RP_CameraModel") {
                if (w.size() >= 2 && iequals(w[1], "RAYTRACE")) RP.CameraModel = CAM_MODEL_RAYTRACE;
                else if (w.size() >= 3 && iequals(w[1], "MODELFILE")) modelFile = rest(w[1]);
                else printf("Line %d: RP_CameraModel must be RAYTRACE or MODELFILE <file>.\n", lineNumber);
            }
            else if (k == "RP_GammaRelaxation") RP.gammaRelaxationFactor = stod(w.at(1));
            else if (k == "RP_BoxSize") read3(RP.BoxSize);
            else if (k == "RP_BoxOrigin") read3(RP.BoxOrigin);
            else if (k == "RP_BoxGridPoints") {
                if (w.size() == 2) { for (int i = 0; i < 3; i++) RP.BoxGridPoints[i] = stoi(w[1]); }
                else if (w.size() >= 4) { for (int i = 0; i < 3; i++) RP.BoxGridPoints[i] = stoi(w[1 + i]); }
            }
            else if (k == "RP_BoxOutputFile") RP.BoxOutputFile = rest(k);
            else if (k == "RP_CameraFileName") RP.CameraFileName = rest(k);
            else if (k == "RP_Blur") RP.VolumeBlur = stod(w.at(1));
            else if (k == "RP_BlurLastIteration") RP.BlurLastIteration = stoi(w.at(1)) != 0;
            else if (k == "RP_ImageScale") RP.ImageScale = stod(w.at(1));
            else if (k == "RP_ImageThreshold") RP.ImageThreshold = stod(w.at(1));
            else if (k == "RP_StepFraction") RP.StepFraction = stod(w.at(1));
            else if (k == "RP_Initialization") setChoice({{"AUTO", INIT_AUTO}, {"UNIFORM", INIT_UNIFORM}, {"MLOS", INIT_MLOS}}, RP.Initialization);
            else if (k == "RP_InitialValue") RP.InitialValue = stod(w.at(1));
            else if (k == "RP_Subsets") { int v = 1; setChoice({{"CAMERA", 1}, {"ALL", 0}}, v); RP.SubsetsPerCamera = v == 1; }
            else if (k == "RP_MARTVariant") setChoice({{"STANDARD", MART_STANDARD}, {"LINEARIZED", MART_LINEARIZED}}, RP.MARTVariant);
            else if (k == "RP_Positivity") RP.Positivity = stoi(w.at(1)) != 0;
            else if (k == "RP_GroundTruthFile") RP.GroundTruthFile = rest(k);
            else if (k == "RP_QualityPadding") RP.QualityPadding = stoi(w.at(1));
            else if (k == "RP_QualityLogFile") RP.QualityLogFile = rest(k);
            else if (k == "RP_SaveEveryIteration") RP.SaveEveryIteration = stoi(w.at(1)) != 0;
            else if (k == "RP_SaveReprojections") RP.SaveReprojections = stoi(w.at(1)) != 0;
            else if (k == "RP_Mode") setChoice({{"RECONSTRUCT", MODE_RECONSTRUCT}, {"FORWARD", MODE_FORWARD}, {"ADJOINT_TEST", MODE_ADJOINT_TEST}}, RP.Mode);
            else if (k == "RP_ForwardVolumeFile") RP.ForwardVolumeFile = rest(k);
            else if (k == "RP_ForwardOutputFile") RP.ForwardOutputFile = rest(k);
            else if (k == "RP_PixelCenterOffset") RP.PixelCenterOffset = stod(w.at(1));
            else if (k == "RP_RayFitPlanes") RP.RayFitPlanes = min(64, max(2, stoi(w.at(1))));
            else if (k == "RP_GainEstimation") setChoice({{"NONE", GAIN_NONE}, {"MAX", GAIN_MAX}, {"REPROJECTION", GAIN_REPROJECTION}}, RP.GainEstimation);
            else if (k == "RP_GainPercentile") RP.GainPercentile = min(100.0, max(1.0, stod(w.at(1))));
            else if (k == "RP_GainIterations") RP.GainIterations = max(0, stoi(w.at(1)));
            else if (k == "RP_RandomSeed") RP.RandomSeed = (unsigned)stoul(w.at(1));
            else if (k == "RP_NumberOfThreadsPerSide" || k == "RP_RaysTracedPerPixel") printf("(%s is not used by R04; ignored)\n", k.c_str());
            else printf("Line %d: parameter not recognized, ignored.\n", lineNumber);
        } catch (const exception& e) { printf("Line %d: could not parse (%s). Ignored.\n", lineNumber, e.what()); }
    }
    if (!header) { printf("Empty input file.\n"); return false; }
    if (!modelFile.empty()) { //read after all lines, so the result does not depend on the line order
        RP.CameraModelFileName = modelFile;
        if (!ReadCameraModelFile(CPvec, RP)) return false;
    }
    for (auto& C : CPvec) InitializeCameraRotationMatrix(C);
    return true;
}

template <typename T>
bool readBigEndianBlock(ifstream& f, long long count, vector<float>* out) {
    if (out == nullptr) { f.seekg((streamoff)(count * (long long)sizeof(T)), ios::cur); return (bool)f; }
    out->resize(count);
    const long long chunk = 1 << 20; vector<char> buf(chunk * sizeof(T));
    for (long long done = 0; done < count; done += chunk) {
        long long n = min(chunk, count - done);
        f.read(buf.data(), n * sizeof(T)); if (!f) return false;
        for (long long i = 0; i < n; i++) { char* p = &buf[i * sizeof(T)]; reverse(p, p + sizeof(T)); T v; memcpy(&v, p, sizeof(T)); (*out)[done + i] = (float)v; }
    }
    return true;
}

bool ReadVTK(const string& fileName, VolumeData& V) {
    //Same reader as CUDA_Raytracer_R18 (legacy VTK, BINARY big-endian, RECTILINEAR_GRID); only EMISSION is kept.
    ifstream f(fileName, ios::binary);
    if (!f) { printf("Unable to open VTK file '%s'.\n", fileName.c_str()); return false; }
    string line;
    auto readLine = [&](string& s) { if (!getline(f, s)) return false; if (!s.empty() && s.back() == '\r') s.pop_back(); return true; };
    for (int i = 0; i < 4; i++) readLine(line);
    long long n = 0; bool found = false;
    while (readLine(line)) {
        vector<string> w = splitWhitespace(line);
        if (w.empty()) continue;
        string k = toLower(w[0]);
        if (k == "dimensions") { for (int i = 0; i < 3; i++) V.dims[i] = stoi(w[1 + i]); n = (long long)V.dims[0] * V.dims[1] * V.dims[2]; }
        else if (k == "x_coordinates" || k == "y_coordinates" || k == "z_coordinates") {
            vector<float> c; long long m = stoll(w[1]);
            bool ok = toLower(w[2]) == "double" ? readBigEndianBlock<double>(f, m, &c) : readBigEndianBlock<float>(f, m, &c);
            if (!ok) return false;
            V.Coord[k[0] - 'x'].assign(c.begin(), c.end());
        } else if (k == "point_data") {}
        else if (k == "scalars") {
            string name = toLower(w[1]), type = toLower(w[2]);
            do { if (!readLine(line)) return false; } while (trim(line).empty());
            vector<float>* dst = (name == "emission") ? &V.Emission : nullptr;
            if (dst) found = true;
            bool ok = type == "double" ? readBigEndianBlock<double>(f, n, dst) : readBigEndianBlock<float>(f, n, dst);
            if (!ok) return false;
        } else { printf("Unsupported VTK section '%s'.\n", w[0].c_str()); return false; }
    }
    if (!found) printf("VTK file '%s' has no EMISSION field.\n", fileName.c_str());
    return found;
}

void VolumeGeometryFromCoords(const VolumeData& V, double size[3], double centre[3]) {
    //Cell-centred coordinates -> box size and centre
    for (int a = 0; a < 3; a++) {
        const vector<double>& c = V.Coord[a]; int N = V.dims[a];
        if ((int)c.size() == N && N >= 2) { double d = (c[N - 1] - c[0]) / (N - 1); size[a] = N * fabs(d); centre[a] = 0.5 * (c[0] + c[N - 1]); }
    }
}

bool SaveVTK(const string& fileName, const vector<float>& E, const TomoParameters& RP) {
    //R04: cell-centred coordinates (R03 wrote (i+0.5)/N coordinates for a volume computed at i/(N-1)); the volume is
    //byte-swapped into a copy (R03 swapped the live buffer in place) and nothing leaks.
    filesystem::path p(fileName);
    if (!p.parent_path().empty()) filesystem::create_directories(p.parent_path());
    ofstream f(fileName, ios::binary);
    if (!f) { printf("Error opening '%s' for output!\n", fileName.c_str()); return false; }
    const int* N = RP.BoxGridPoints;
    f << "# vtk DataFile Version 2.0\nGlowbox tomographic reconstruction (CUDA_Tomography_R04)\nBINARY\nDATASET RECTILINEAR_GRID\n";
    f << "DIMENSIONS " << N[0] << " " << N[1] << " " << N[2] << "\n";
    auto writeBE = [&](const float* v, size_t n) {
        vector<char> buf(n * 4);
        for (size_t i = 0; i < n; i++) { const char* q = (const char*)&v[i]; for (int b = 0; b < 4; b++) buf[i * 4 + b] = q[3 - b]; }
        f.write(buf.data(), buf.size());
    };
    const char* names[3] = {"X", "Y", "Z"};
    for (int a = 0; a < 3; a++) {
        vector<float> c(N[a]);
        for (int i = 0; i < N[a]; i++) c[i] = (float)(RP.BoxOrigin[a] - RP.BoxSize[a] / 2 + (i + 0.5) * RP.BoxSize[a] / N[a]);
        f << names[a] << "_COORDINATES " << N[a] << " float\n"; writeBE(c.data(), c.size()); f << "\n";
    }
    f << "POINT_DATA " << E.size() << "\nSCALARS EMISSION float\nLOOKUP_TABLE default\n";
    writeBE(E.data(), E.size()); f << "\n";
    printf("Saved %s\n", fileName.c_str());
    return true;
}

bool LoadImage(const string& fileName, vector<float>& img, int& W, int& H) {
    //PFM (float, absolute intensity from CUDA_Raytracer_R18) or any CImg-readable format (BMP, ...). Channel 0.
    try {
        cimg_library::CImg<float> c;
        if (toLower(filesystem::path(fileName).extension().string()) == ".pfm") c.load_pfm(fileName.c_str());
        else c.load(fileName.c_str());
        W = c.width(); H = c.height(); img.resize((size_t)W * H);
        cimg_forXY(c, x, y) { img[(size_t)y * W + x] = c(x, y, 0, 0); }
        return true;
    } catch (const exception& e) { printf("Could not read image '%s': %s\n", fileName.c_str(), e.what()); return false; }
}

void SavePFM(const string& fileName, const vector<float>& img, int W, int H) {
    filesystem::path p(fileName);
    if (!p.parent_path().empty()) filesystem::create_directories(p.parent_path());
    cimg_library::CImg<float> c(W, H);
    cimg_forXY(c, x, y) { c(x, y) = img[(size_t)y * W + x]; }
    c.save_pfm(fileName.c_str());
}
#pragma endregion

// ====================Rays================
#pragma region
bool ClipToBox(const double o[3], const double d[3], const TomoParameters& RP, float4& entry, float4& dir) {
    double tN = -1e300, tF = 1e300;
    for (int a = 0; a < 3; a++) {
        double lo = RP.BoxOrigin[a] - RP.BoxSize[a] / 2, hi = RP.BoxOrigin[a] + RP.BoxSize[a] / 2;
        if (fabs(d[a]) < 1e-300) { if (o[a] < lo || o[a] > hi) { tF = -1; break; } }
        else { double t1 = (lo - o[a]) / d[a], t2 = (hi - o[a]) / d[a]; if (t1 > t2) swap(t1, t2); tN = max(tN, t1); tF = min(tF, t2); }
    }
    double t0 = max(tN, 0.0);
    dir = make_float4((float)d[0], (float)d[1], (float)d[2], 0.f);
    if (tF <= t0) { entry = make_float4(0, 0, 0, 0); return false; }
    entry = make_float4((float)(o[0] + t0 * d[0]), (float)(o[1] + t0 * d[1]), (float)(o[2] + t0 * d[2]), (float)(tF - t0));
    return true;
}

void BuildRays(const vector<CameraParameters>& CPvec, const TomoParameters& RP, RaySet& RS) {
    //R04: every camera model becomes one straight ray per pixel, clipped to the box (entry point + chord length).
    //RAYTRACE: chief ray through the lens centre, identical to CUDA_Raytracer_R18 (pixel centre = index + 0.5).
    //POLYNOMIAL / PINHOLE: pixel (index + RP_PixelCenterOffset) inverted exactly at RP_RayFitPlanes z planes spanning
    //the box, then a least-squares line x(z), y(z) through those points. The deviation of the points from the line
    //(curvature of the DaVis polynomial line of sight) is reported.
    size_t nCam = CPvec.size();
    RS.camOffset.assign(nCam + 1, 0);
    for (size_t c = 0; c < nCam; c++) RS.camOffset[c + 1] = RS.camOffset[c] + RS.width[c] * RS.height[c];
    size_t total = RS.camOffset[nCam];
    RS.entry.assign(total, make_float4(0, 0, 0, 0)); RS.dir.assign(total, make_float4(0, 0, 0, 0));
    double minVoxel = min(min(RP.BoxSize[0] / RP.BoxGridPoints[0], RP.BoxSize[1] / RP.BoxGridPoints[1]), RP.BoxSize[2] / RP.BoxGridPoints[2]);

    for (size_t c = 0; c < nCam; c++) {
        const CameraParameters& C = CPvec[c];
        int W = RS.width[c], H = RS.height[c];
        long long hits = 0, failed = 0; double maxDev = 0;
        if (RP.CameraModel == CAM_MODEL_RAYTRACE) {
            const double (&R)[3][3] = C.cameraRotationMatrix;
            double o[3]; for (int i = 0; i < 3; i++) o[i] = C.cameraSensorPosition[i] - R[i][2] * C.lensZlocation;
            #pragma omp parallel for reduction(+:hits)
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                double x1 = (((x + 0.5) / W) - 0.5) * C.sensorWidth, y1 = (((y + 0.5) / H) - 0.5) * C.sensorHeight;
                double l[3] = {x1 / C.lensZlocation, y1 / C.lensZlocation, -1.0}, d[3], n = 0;
                for (int i = 0; i < 3; i++) { d[i] = R[i][0] * l[0] + R[i][1] * l[1] + R[i][2] * l[2]; n += d[i] * d[i]; }
                n = sqrt(n); for (int i = 0; i < 3; i++) d[i] /= n;
                size_t idx = RS.camOffset[c] + (size_t)y * W + x;
                hits += ClipToBox(o, d, RP, RS.entry[idx], RS.dir[idx]);
            }
        } else {
            int K = RP.RayFitPlanes;
            double zlo = (RP.BoxOrigin[2] - RP.BoxSize[2] / 2) * 1000, zhi = (RP.BoxOrigin[2] + RP.BoxSize[2] / 2) * 1000; //mm
            vector<PlaneModel> planes(K);
            for (int k = 0; k < K; k++) {
                planes[k].model = RP.CameraModel; planes[k].z_mm = zlo + (zhi - zlo) * k / (K - 1); planes[k].pin = &C.PinholeModel;
                if (RP.CameraModel == CAM_MODEL_POLYNOMIAL) planes[k].poly = InterpolatePolynomialParameters(C, planes[k].z_mm);
            }
            if (RP.CameraModel == CAM_MODEL_POLYNOMIAL && (zlo < C.PlanesWC.front().zPosition - 1e-9 || zhi > C.PlanesWC.back().zPosition + 1e-9))
                printf("WARNING: camera %zu: the box z range [%.2f, %.2f] mm extends beyond the calibrated planes [%.2f, %.2f] mm (extrapolating).\n",
                       c, zlo, zhi, C.PlanesWC.front().zPosition, C.PlanesWC.back().zPosition);
            double X0 = RP.BoxOrigin[0] * 1000, Y0 = RP.BoxOrigin[1] * 1000;
            vector<double> rowDev(H, 0.0); //per-row maximum (MSVC OpenMP 2.0 has no max reduction)
            long long outside = 0; //rays with an inverted point outside the normalized polynomial domain |s|,|t| <= 1
            #pragma omp parallel for reduction(+:hits, failed, outside) schedule(dynamic, 4)
            for (int y = 0; y < H; y++) {
                double gX[64], gY[64]; bool haveGuess = false;
                for (int x = 0; x < W; x++) {
                    double u = x + RP.PixelCenterOffset, v = y + RP.PixelCenterOffset;
                    double Xs[64], Ys[64], Zs[64]; bool ok = true;
                    for (int k = 0; k < K && ok; k++) {
                        double X = haveGuess ? gX[k] : X0, Y = haveGuess ? gY[k] : Y0;
                        if (!InvertAtPlane(planes[k], u, v, X, Y)) { X = X0; Y = Y0; ok = InvertAtPlane(planes[k], u, v, X, Y); }
                        Xs[k] = X; Ys[k] = Y; Zs[k] = planes[k].z_mm;
                    }
                    size_t idx = RS.camOffset[c] + (size_t)y * W + x;
                    if (!ok) { failed++; haveGuess = false; continue; }
                    for (int k = 0; k < K; k++) { gX[k] = Xs[k]; gY[k] = Ys[k]; }
                    haveGuess = true;
                    //least squares X = a + b Z, Y = c + d Z
                    double mz = 0, mx = 0, my = 0; for (int k = 0; k < K; k++) { mz += Zs[k]; mx += Xs[k]; my += Ys[k]; }
                    mz /= K; mx /= K; my /= K;
                    double szz = 0, sxz = 0, syz = 0; for (int k = 0; k < K; k++) { szz += (Zs[k] - mz) * (Zs[k] - mz); sxz += (Xs[k] - mx) * (Zs[k] - mz); syz += (Ys[k] - my) * (Zs[k] - mz); }
                    double bx = sxz / szz, by = syz / szz;
                    double devPix = 0;
                    for (int k = 0; k < K; k++) {
                        double ex = Xs[k] - (mx + bx * (Zs[k] - mz)), ey = Ys[k] - (my + by * (Zs[k] - mz));
                        devPix = max(devPix, sqrt(ex * ex + ey * ey) / 1000.0 / minVoxel);
                    }
                    double o[3] = {(mx + bx * (zlo - mz)) / 1000, (my + by * (zlo - mz)) / 1000, zlo / 1000};
                    double d[3] = {bx, by, 1.0}; double n = sqrt(bx * bx + by * by + 1); for (int i = 0; i < 3; i++) d[i] /= n;
                    for (int i = 0; i < 3; i++) o[i] -= d[i]; //start 1 m before the lowest plane so the slab test sees the whole box
                    bool hit = ClipToBox(o, d, RP, RS.entry[idx], RS.dir[idx]);
                    hits += hit;
                    if (hit) rowDev[y] = max(rowDev[y], devPix);
                    if (hit && RP.CameraModel == CAM_MODEL_POLYNOMIAL) {
                        bool out = false;
                        for (int k = 0; k < K; k++) {
                            const PolynomialParameters& P = planes[k].poly;
                            double sN = 2 * ((Xs[k] - P.ox) / P.fx - P.s0) / P.nx, tN = 2 * ((Ys[k] - P.oy) / P.fy - P.t0) / P.ny;
                            if (fabs(sN) > 1 || fabs(tN) > 1) out = true;
                        }
                        outside += out;
                    }
                }
            }
            for (double v : rowDev) maxDev = max(maxDev, v);
            if (outside) printf("WARNING: camera %zu: %lld of the rays crossing the box have line-of-sight points outside the normalized polynomial domain (|s| or |t| > 1); the polynomial is extrapolated there.\n", c, outside);
            printf("Camera %zu: line-of-sight curvature (max deviation of the inverted plane points from the fitted ray) = %.4f voxels\n", c, maxDev);
        }
        printf("Camera %zu: %d x %d pixels, %lld rays intersect the box", c, W, H, hits);
        if (failed) printf(", %lld pixels could not be inverted (ignored)", failed);
        printf("\n");
    }
}
#pragma endregion

// ====================Projector (shared by GPU kernels and the CPU sequential algorithms)================
#pragma region
__host__ __device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__host__ __device__ __forceinline__ void TrilinearWeights(const Grid& g, float px, float py, float pz, int idx[8], float w[8]) {
    //Cell-centred trilinear interpolation with clamping to the edge voxel (identical to the CUDA texture used by R18)
    float p[3] = {px, py, pz}; int i0[3], i1[3]; float f[3];
    for (int a = 0; a < 3; a++) {
        float u = (p[a] - g.bmin[a]) * g.invd[a] - 0.5f;
        float fl = floorf(u); f[a] = u - fl; int i = (int)fl;
        i0[a] = clampi(i, 0, g.n[a] - 1); i1[a] = clampi(i + 1, 0, g.n[a] - 1);
    }
    int sy = g.n[0], sz = g.n[0] * g.n[1];
    for (int k = 0; k < 8; k++) {
        int bx = k & 1, by = (k >> 1) & 1, bz = (k >> 2) & 1;
        idx[k] = (bx ? i1[0] : i0[0]) + (by ? i1[1] : i0[1]) * sy + (bz ? i1[2] : i0[2]) * sz;
        w[k] = (bx ? f[0] : 1 - f[0]) * (by ? f[1] : 1 - f[1]) * (bz ? f[2] : 1 - f[2]);
    }
}

__host__ __device__ __forceinline__ void RaySteps(const float4& e, float step, int& ns, float& h) {
    //Same partition as CUDA_Raytracer_R18: integer number of equal steps <= step, sampled at the midpoints
    ns = (int)ceilf(e.w / step); if (ns < 1) ns = 1; h = e.w / ns;
}

__global__ void kForward(const float4* entry, const float4* dir, int n, const float* x, Grid g, float* p) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float4 e = entry[r];
    if (e.w <= 0.f) { p[r] = 0.f; return; }
    float4 d = dir[r]; int ns; float h; RaySteps(e, g.step, ns, h);
    float acc = 0.f; int idx[8]; float w[8];
    for (int s = 0; s < ns; s++) {
        float t = (s + 0.5f) * h;
        TrilinearWeights(g, e.x + t * d.x, e.y + t * d.y, e.z + t * d.z, idx, w);
        float v = 0.f;
        for (int k = 0; k < 8; k++) v += w[k] * x[idx[k]];
        acc += v;
    }
    p[r] = acc * h;
}

__global__ void kBack(const float4* entry, const float4* dir, int n, const float* rv, Grid g, float* num, float* den) {
    //Exact transpose of kForward: num += A^T rv, den += A^T 1 (column sums). Atomic adds -> no race conditions.
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float4 e = entry[r];
    if (e.w <= 0.f) return;
    float val = rv ? rv[r] : 1.f;
    if (val == 0.f && den == nullptr) return;
    float4 d = dir[r]; int ns; float h; RaySteps(e, g.step, ns, h);
    int idx[8]; float w[8];
    for (int s = 0; s < ns; s++) {
        float t = (s + 0.5f) * h;
        TrilinearWeights(g, e.x + t * d.x, e.y + t * d.y, e.z + t * d.z, idx, w);
        for (int k = 0; k < 8; k++) {
            float a = w[k] * h;
            if (a == 0.f) continue;
            if (val != 0.f) atomicAdd(&num[idx[k]], a * val);
            if (den) atomicAdd(&den[idx[k]], a);
        }
    }
}

#define RESID_SART 0
#define RESID_SMART 1
#define RESID_MLOS 2
__global__ void kResidual(const float4* entry, const float* b, const float* p, int n, int kind, float* rv) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float L = entry[r].w;
    if (L <= 0.f) { rv[r] = 0.f; return; }
    if (kind == RESID_SART) rv[r] = (b[r] - p[r]) / L; //row sum of A is exactly the chord length
    else if (kind == RESID_MLOS) rv[r] = b[r] / L;
    else { //SMART: log of the measured/projected ratio, ratio limited to [1e-6, 1e6]
        float bb = b[r], pp = p[r];
        float ratio;
        if (pp <= 1e-30f) ratio = (bb <= 0.f) ? 1.f : 1e6f;
        else ratio = fminf(fmaxf(bb / pp, 1e-6f), 1e6f);
        rv[r] = logf(ratio);
    }
}

__global__ void kUpdate(float* x, const float* num, const float* den, size_t n, int kind, float lambda, int positivity) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= n) return;
    float D = den[j];
    if (D <= 0.f) return; //voxel not seen by this subset
    if (kind == RESID_SART) { float v = x[j] + lambda * num[j] / D; x[j] = (positivity && v < 0.f) ? 0.f : v; }
    else x[j] = x[j] * expf(fminf(lambda * num[j] / D, 30.f));
}

__global__ void kMLOSAccumulate(const float* num, const float* den, float* logsum, float* count, size_t n) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= n) return;
    if (den[j] <= 0.f) return;
    float v = num[j] / den[j];
    logsum[j] += (v > 0.f) ? logf(v) : -1e30f;
    count[j] += 1.f;
}

__global__ void kMLOSFinish(float* x, const float* logsum, const float* count, size_t n) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= n) return;
    x[j] = (count[j] > 0.f && logsum[j] > -1e29f) ? expf(logsum[j] / count[j]) : 0.f; //geometric mean over cameras
}

__global__ void kBlurAxis(const float* in, float* out, int nx, int ny, int nz, int axis, const float* wts, int R) {
    //One pass of a separable, true Gaussian (R04; R03 used exp(-0.5*n/R), which is asymmetric and shifted the volume)
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n = (size_t)nx * ny * nz;
    if (j >= n) return;
    int i = (int)(j % nx), k = (int)((j / nx) % ny), l = (int)(j / ((size_t)nx * ny));
    int pos = axis == 0 ? i : (axis == 1 ? k : l), len = axis == 0 ? nx : (axis == 1 ? ny : nz);
    size_t stride = axis == 0 ? 1 : (axis == 1 ? (size_t)nx : (size_t)nx * ny);
    float acc = 0.f, ws = 0.f;
    for (int o = -R; o <= R; o++) {
        int q = pos + o;
        if (q < 0 || q >= len) continue; //renormalized at the edges
        float w = wts[o + R];
        acc += w * in[j + (long long)o * (long long)stride]; ws += w;
    }
    out[j] = acc / ws;
}
#pragma endregion

// ====================GPU reconstruction state================
#pragma region
struct Gpu {
    Grid g; size_t nVox = 0; int nRays = 0;
    float4* entry = nullptr; float4* dir = nullptr;
    float *b = nullptr, *p = nullptr, *rv = nullptr;
    float *x = nullptr, *num = nullptr, *den = nullptr, *tmp = nullptr;
};
const int TPB = 256;
inline unsigned nb(size_t n) { return (unsigned)((n + TPB - 1) / TPB); }

Grid MakeGrid(const TomoParameters& RP) {
    Grid g;
    double minD = 1e300;
    for (int a = 0; a < 3; a++) {
        g.n[a] = RP.BoxGridPoints[a];
        double d = RP.BoxSize[a] / RP.BoxGridPoints[a];
        g.bmin[a] = (float)(RP.BoxOrigin[a] - RP.BoxSize[a] / 2);
        g.invd[a] = (float)(1.0 / d);
        minD = min(minD, d);
    }
    g.step = (float)(RP.StepFraction * minD);
    return g;
}

void Forward(Gpu& G, int r0, int r1) {
    if (r1 <= r0) return;
    kForward<<<nb(r1 - r0), TPB>>>(G.entry + r0, G.dir + r0, r1 - r0, G.x, G.g, G.p + r0);
    CUDA_CHECK(cudaGetLastError());
}

void Back(Gpu& G, int r0, int r1, bool withDen) {
    CUDA_CHECK(cudaMemset(G.num, 0, G.nVox * sizeof(float)));
    if (withDen) CUDA_CHECK(cudaMemset(G.den, 0, G.nVox * sizeof(float)));
    if (r1 <= r0) return;
    kBack<<<nb(r1 - r0), TPB>>>(G.entry + r0, G.dir + r0, r1 - r0, G.rv + r0, G.g, G.num, withDen ? G.den : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void SimultaneousStep(Gpu& G, int r0, int r1, int kind, float lambda, bool positivity) {
    //SART: x_j += lambda * sum_i a_ij (b_i - p_i)/L_i / sum_i a_ij
    //SMART: x_j *= exp(lambda * sum_i a_ij log(b_i/p_i) / sum_i a_ij)
    Forward(G, r0, r1);
    kResidual<<<nb(r1 - r0), TPB>>>(G.entry + r0, G.b + r0, G.p + r0, r1 - r0, kind, G.rv + r0);
    CUDA_CHECK(cudaGetLastError());
    Back(G, r0, r1, true);
    kUpdate<<<nb(G.nVox), TPB>>>(G.x, G.num, G.den, G.nVox, kind, lambda, positivity ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

void BlurVolume(Gpu& G, double sigma) {
    int R = max(1, (int)ceil(3 * sigma));
    vector<float> w(2 * R + 1);
    for (int o = -R; o <= R; o++) w[o + R] = (float)exp(-0.5 * (o / sigma) * (o / sigma));
    float* dw; CUDA_CHECK(cudaMalloc(&dw, w.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int axis = 0; axis < 3; axis++) {
        kBlurAxis<<<nb(G.nVox), TPB>>>(G.x, G.tmp, G.g.n[0], G.g.n[1], G.g.n[2], axis, dw, R);
        CUDA_CHECK(cudaGetLastError());
        swap(G.x, G.tmp);
    }
    CUDA_CHECK(cudaFree(dw));
}
#pragma endregion

// ====================Sequential CPU algorithms (ART, MART)================
#pragma region
void SequentialIteration(vector<float>& x, const RaySet& RS, const Grid& g, const vector<int>& order, int algorithm,
                         double lambda, int martVariant, bool positivity) {
    //Row-action ART/MART, one ray at a time, in the given order (single-threaded, deterministic).
    //R04: the ray's samples are accumulated into a de-duplicated row a_ij = sum over samples of (weight * h), so a voxel
    //touched by several samples is updated once with its total weight. R03 updated per sample, which counted voxels
    //2-8 times (over-relaxing ART by ~ the number of samples per voxel and compounding MART corrections).
    static vector<float> acc; static vector<int> touched;
    if (acc.size() != x.size()) acc.assign(x.size(), 0.f);
    touched.reserve(16384);
    for (int r : order) {
        const float4 e = RS.entry[r];
        if (e.w <= 0.f) continue;
        const float4 d = RS.dir[r]; int ns; float h; RaySteps(e, g.step, ns, h);
        int idx[8]; float w[8];
        touched.clear();
        for (int s = 0; s < ns; s++) {
            float t = (s + 0.5f) * h;
            TrilinearWeights(g, e.x + t * d.x, e.y + t * d.y, e.z + t * d.z, idx, w);
            for (int k = 0; k < 8; k++) {
                float a = w[k] * h;
                if (a <= 0.f) continue;
                if (acc[idx[k]] == 0.f) touched.push_back(idx[k]);
                acc[idx[k]] += a;
            }
        }
        double proj = 0, norm2 = 0; float amax = 0;
        for (int j : touched) { proj += (double)acc[j] * x[j]; norm2 += (double)acc[j] * acc[j]; amax = max(amax, acc[j]); }
        double bi = RS.b[r];
        if (algorithm == ART) {
            double c = lambda * (bi - proj) / norm2;
            for (int j : touched) { float v = x[j] + (float)(c * acc[j]); x[j] = (positivity && v < 0.f) ? 0.f : v; }
        } else if (proj > 0) { //MART
            double ratio = bi / proj;
            if (martVariant == MART_STANDARD) {
                for (int j : touched) x[j] = (float)(x[j] * pow(ratio, lambda * acc[j] / amax)); //ratio = 0 zeroes the voxels
            } else { //R03 'formulation 2' (linearized), kept for comparison
                for (int j : touched) { double c = 1 - lambda * (acc[j] / amax) * (1 - ratio); if (c > 0) x[j] = (float)(x[j] * c); }
            }
        }
        for (int j : touched) acc[j] = 0.f;
    }
}

vector<int> RayOrder(const RaySet& RS, int pixelOrder, unsigned seed) {
    vector<int> order;
    for (int r = 0; r < (int)RS.b.size(); r++) if (RS.entry[r].w > 0.f) order.push_back(r);
    if (pixelOrder == PXORDER_BRIGHTNESS) stable_sort(order.begin(), order.end(), [&](int a, int b) { return RS.b[a] > RS.b[b]; });
    else if (pixelOrder == PXORDER_RANDOM) { mt19937 rng(seed); shuffle(order.begin(), order.end(), rng); }
    return order;
}
#pragma endregion

// ====================Quality metrics================
#pragma region
vector<float> ResampleToGrid(const VolumeData& V, const TomoParameters& RP) {
    //Trilinear (cell-centred) interpolation of a ground-truth volume at the reconstruction cell centres; 0 outside it.
    double size[3] = {0, 0, 0}, centre[3] = {0, 0, 0};
    VolumeGeometryFromCoords(V, size, centre);
    Grid gv; for (int a = 0; a < 3; a++) { gv.n[a] = V.dims[a]; gv.bmin[a] = (float)(centre[a] - size[a] / 2); gv.invd[a] = (float)(V.dims[a] / size[a]); }
    const int* N = RP.BoxGridPoints;
    vector<float> out((size_t)N[0] * N[1] * N[2]);
    #pragma omp parallel for
    for (int k = 0; k < N[2]; k++) for (int j = 0; j < N[1]; j++) for (int i = 0; i < N[0]; i++) {
        double p[3]; int ii[3] = {i, j, k}; bool inside = true;
        for (int a = 0; a < 3; a++) {
            p[a] = RP.BoxOrigin[a] - RP.BoxSize[a] / 2 + (ii[a] + 0.5) * RP.BoxSize[a] / N[a];
            if (p[a] < centre[a] - size[a] / 2 || p[a] > centre[a] + size[a] / 2) inside = false;
        }
        float v = 0.f;
        if (inside) { int idx[8]; float w[8]; TrilinearWeights(gv, (float)p[0], (float)p[1], (float)p[2], idx, w); for (int q = 0; q < 8; q++) v += w[q] * V.Emission[idx[q]]; }
        out[i + (size_t)N[0] * (j + (size_t)N[1] * k)] = v;
    }
    return out;
}

struct Quality { double Q, NRMSE, NRMSE_scaled, scale; };
Quality ComputeQuality(const vector<float>& x, const vector<float>& gt, const TomoParameters& RP) {
    //Q = sum(x g)/sqrt(sum x^2 sum g^2) (Elsinga et al. 2006); NRMSE = ||x-g||/||g||; NRMSE_scaled uses the best scale a*x.
    const int* N = RP.BoxGridPoints; int P = RP.QualityPadding;
    double sxg = 0, sxx = 0, sgg = 0;
    for (int k = P; k < N[2] - P; k++) for (int j = P; j < N[1] - P; j++) for (int i = P; i < N[0] - P; i++) {
        size_t q = i + (size_t)N[0] * (j + (size_t)N[1] * k);
        sxg += (double)x[q] * gt[q]; sxx += (double)x[q] * x[q]; sgg += (double)gt[q] * gt[q];
    }
    Quality Qm;
    Qm.Q = sxg / sqrt(max(sxx * sgg, 1e-300));
    Qm.NRMSE = sqrt(max(sxx - 2 * sxg + sgg, 0.0) / max(sgg, 1e-300));
    Qm.scale = sxg / max(sxx, 1e-300);
    Qm.NRMSE_scaled = sqrt(max(Qm.scale * Qm.scale * sxx - 2 * Qm.scale * sxg + sgg, 0.0) / max(sgg, 1e-300));
    return Qm;
}

vector<double> ReprojectionError(Gpu& G, const RaySet& RS, vector<float>& pHost) {
    //Per camera ||b - Ax|| / ||b|| over the pixels whose ray crosses the box
    Forward(G, 0, G.nRays);
    pHost.resize(G.nRays);
    CUDA_CHECK(cudaMemcpy(pHost.data(), G.p, G.nRays * sizeof(float), cudaMemcpyDeviceToHost));
    vector<double> e;
    for (size_t c = 0; c + 1 < RS.camOffset.size(); c++) {
        double num = 0, den = 0;
        for (int r = RS.camOffset[c]; r < RS.camOffset[c + 1]; r++) if (RS.entry[r].w > 0.f) { double dd = RS.b[r] - pHost[r]; num += dd * dd; den += (double)RS.b[r] * RS.b[r]; }
        e.push_back(sqrt(num / max(den, 1e-300)));
    }
    return e;
}
#pragma endregion

// ====================Drivers================
#pragma region
void AllocateGpu(Gpu& G, const RaySet& RS, const TomoParameters& RP) {
    G.g = MakeGrid(RP);
    G.nVox = (size_t)RP.BoxGridPoints[0] * RP.BoxGridPoints[1] * RP.BoxGridPoints[2];
    G.nRays = (int)RS.entry.size();
    CUDA_CHECK(cudaMalloc(&G.entry, G.nRays * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&G.dir, G.nRays * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&G.b, G.nRays * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.p, G.nRays * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.rv, G.nRays * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.x, G.nVox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.num, G.nVox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.den, G.nVox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.tmp, G.nVox * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(G.entry, RS.entry.data(), G.nRays * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.dir, RS.dir.data(), G.nRays * sizeof(float4), cudaMemcpyHostToDevice));
}

void FreeGpu(Gpu& G) {
    for (void* p : {(void*)G.entry, (void*)G.dir, (void*)G.b, (void*)G.p, (void*)G.rv, (void*)G.x, (void*)G.num, (void*)G.den, (void*)G.tmp})
        if (p) CUDA_CHECK(cudaFree(p));
    G = Gpu();
}

void PrintGpuMemory(const char* when) {
    size_t fr = 0, tot = 0; CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    printf("GPU memory %s: %zu MB free of %zu MB\n", when, fr >> 20, tot >> 20);
}

bool LoadFrameImages(const vector<CameraParameters>& CPvec, const TomoParameters& RP, int frame, RaySet& RS, bool& sizeChanged) {
    size_t nCam = CPvec.size();
    vector<vector<float>> imgs(nCam); vector<int> W(nCam), H(nCam);
    for (size_t c = 0; c < nCam; c++) {
        string fn = FileNameFor(RP.CameraFileName, (int)c, frame);
        if (!LoadImage(fn, imgs[c], W[c], H[c])) return false;
        if (CPvec[c].SizeSpecified && (CPvec[c].ImageWidthPixels != W[c] || CPvec[c].ImageHeightPixels != H[c]))
            printf("WARNING: camera %zu: image %s is %d x %d but the config says %d x %d; using the image size.\n", c, fn.c_str(), W[c], H[c], CPvec[c].ImageWidthPixels, CPvec[c].ImageHeightPixels);
        printf("Loaded %s (%d x %d)\n", fn.c_str(), W[c], H[c]);
    }
    sizeChanged = RS.width != W || RS.height != H;
    RS.width = W; RS.height = H;
    RS.braw.clear();
    for (size_t c = 0; c < nCam; c++) for (float v : imgs[c]) {
        float s = (float)(v * RP.ImageScale);
        RS.braw.push_back(s < RP.ImageThreshold ? 0.f : s);
    }
    RS.b = RS.braw; //gains are applied once the rays (and camOffset) exist: ApplyGains
    return true;
}

// ----Per-camera gains (R04.1)----
//The solver fits b = braw / g_c. The total gain of camera c is g_c = CP_ImageGain(c) * a_c, where the automatic factor
//a_c comes from RP_GainEstimation. Only relative gains are observable (scaling all gains scales the volume), so the
//automatic factors are normalized to a geometric mean of 1: the volume keeps the units of the user-gained images.
void ApplyGains(RaySet& RS, const vector<double>& gain) {
    for (size_t c = 0; c + 1 < RS.camOffset.size(); c++) {
        float inv = (float)(1.0 / gain[c]);
        for (int r = RS.camOffset[c]; r < RS.camOffset[c + 1]; r++) RS.b[r] = RS.braw[r] * inv;
    }
}

void NormalizeGeometricMean(vector<double>& a) {
    double s = 0; for (double v : a) s += log(v);
    double m = exp(s / a.size()); for (double& v : a) v /= m;
}

vector<double> GainsFromImageMax(const RaySet& RS, const vector<CameraParameters>& CPvec, double percentile) {
    //a_c = percentile (default: maximum) of braw/userGain over the pixels whose ray crosses the box
    vector<double> a(CPvec.size(), 1.0);
    for (size_t c = 0; c < CPvec.size(); c++) {
        vector<float> v;
        for (int r = RS.camOffset[c]; r < RS.camOffset[c + 1]; r++) if (RS.entry[r].w > 0.f) v.push_back((float)(RS.braw[r] / CPvec[c].ImageGain));
        if (v.empty()) continue;
        size_t q = (size_t)llround((percentile / 100.0) * (v.size() - 1));
        nth_element(v.begin(), v.begin() + q, v.end());
        if (v[q] > 0) a[c] = v[q];
    }
    for (size_t c = 0; c < a.size(); c++) if (a[c] <= 0) a[c] = 1.0;
    NormalizeGeometricMean(a);
    return a;
}

bool UpdateGainsFromReprojection(const RaySet& RS, const vector<float>& p, vector<double>& a) {
    //Fits each camera's current (gained) image to its reprojection p = Ax with a least-squares slope over the rays that
    //cross the box, s_c = sum(b p) / sum(p^2): if s_c > 1 the camera's image is s_c times brighter than the volume
    //explains, so its gain grows by s_c (a_c <- a_c s_c), then the a_c are renormalized. Weighting by p makes light
    //the volume cannot explain (p ~ 0, e.g. emission outside the box) count little. The volume is then re-fitted by
    //the next iteration, so gains and volume are estimated alternately.
    vector<double> s(a.size(), 1.0);
    for (size_t c = 0; c < a.size(); c++) {
        double bp = 0, pp = 0;
        for (int r = RS.camOffset[c]; r < RS.camOffset[c + 1]; r++) if (RS.entry[r].w > 0.f) { bp += (double)RS.b[r] * p[r]; pp += (double)p[r] * p[r]; }
        if (pp <= 0 || bp <= 0) return false; //no signal: keep the gains
        s[c] = bp / pp; //how much brighter the gained image is than the reprojection
    }
    for (size_t c = 0; c < a.size(); c++) a[c] *= s[c];
    NormalizeGeometricMean(a);
    return true;
}

void InitializeVolume(Gpu& G, const RaySet& RS, const TomoParameters& RP) {
    bool multiplicative = RP.TomographyAlgorithm == MART || RP.TomographyAlgorithm == SMART;
    int init = RP.Initialization;
    if (init == INIT_AUTO) init = multiplicative ? INIT_UNIFORM : -1; //additive algorithms start from 0
    if (init == INIT_MLOS) {
        //Multiplicative line-of-sight: geometric mean over cameras of the back-projected b_i / L_i (weighted by a_ij)
        float *logsum, *count;
        CUDA_CHECK(cudaMalloc(&logsum, G.nVox * sizeof(float))); CUDA_CHECK(cudaMalloc(&count, G.nVox * sizeof(float)));
        CUDA_CHECK(cudaMemset(logsum, 0, G.nVox * sizeof(float))); CUDA_CHECK(cudaMemset(count, 0, G.nVox * sizeof(float)));
        for (size_t c = 0; c + 1 < RS.camOffset.size(); c++) {
            int r0 = RS.camOffset[c], r1 = RS.camOffset[c + 1];
            kResidual<<<nb(r1 - r0), TPB>>>(G.entry + r0, G.b + r0, G.p + r0, r1 - r0, RESID_MLOS, G.rv + r0);
            CUDA_CHECK(cudaGetLastError());
            Back(G, r0, r1, true);
            kMLOSAccumulate<<<nb(G.nVox), TPB>>>(G.num, G.den, logsum, count, G.nVox);
            CUDA_CHECK(cudaGetLastError());
        }
        kMLOSFinish<<<nb(G.nVox), TPB>>>(G.x, logsum, count, G.nVox);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(logsum)); CUDA_CHECK(cudaFree(count));
        printf("Initialization: MLOS\n");
        return;
    }
    float v0 = 0.f;
    if (init == INIT_UNIFORM) {
        if (RP.InitialValue > 0) v0 = (float)RP.InitialValue;
        else { //mean emission that reproduces the mean measured intensity: sum(b)/sum(L)
            double sb = 0, sl = 0;
            for (size_t r = 0; r < RS.b.size(); r++) if (RS.entry[r].w > 0.f) { sb += RS.b[r]; sl += RS.entry[r].w; }
            v0 = (float)(sl > 0 ? sb / sl : 1.0);
        }
        if (v0 <= 0.f) v0 = 1e-6f;
    }
    vector<float> h(G.nVox, v0);
    CUDA_CHECK(cudaMemcpy(G.x, h.data(), G.nVox * sizeof(float), cudaMemcpyHostToDevice));
    printf("Initialization: uniform %g\n", v0);
}

string IterationFileName(const string& base, int it) {
    filesystem::path p(base);
    return (p.parent_path() / (p.stem().string() + "_it" + to_string(it) + p.extension().string())).string();
}

bool Reconstruct(vector<CameraParameters>& CPvec, TomoParameters& RP) {
    const char* algName[] = {"ART", "SART", "MART", "SMART"};
    RaySet RS; Gpu G; bool built = false;
    vector<float> gt; bool haveGT = false;
    if (!RP.GroundTruthFile.empty()) {
        VolumeData V;
        if (ReadVTK(RP.GroundTruthFile, V)) { gt = ResampleToGrid(V, RP); haveGT = true; printf("Ground truth %s resampled onto the reconstruction grid.\n", RP.GroundTruthFile.c_str()); }
        else printf("WARNING: ground truth not available; quality metrics disabled.\n");
    }
    FILE* log = fopen(RP.QualityLogFile.c_str(), "w");
    if (log) {
        fprintf(log, "frame,iteration,time_s,Q,NRMSE,NRMSE_scaled,scale");
        for (size_t c = 0; c < CPvec.size(); c++) fprintf(log, ",reproj_cam%zu", c);
        for (size_t c = 0; c < CPvec.size(); c++) fprintf(log, ",gain_cam%zu", c);
        fprintf(log, "\n");
    }
    const char* gainName[] = {"NONE", "MAX", "REPROJECTION"};
    vector<double> userGain(CPvec.size()), autoGain(CPvec.size(), 1.0), gain(CPvec.size());
    for (size_t c = 0; c < CPvec.size(); c++) userGain[c] = CPvec[c].ImageGain;
    auto setGains = [&]() {
        for (size_t c = 0; c < gain.size(); c++) gain[c] = userGain[c] * autoGain[c];
        ApplyGains(RS, gain);
    };
    bool sequential = RP.TomographyAlgorithm == ART || RP.TomographyAlgorithm == MART;
    int kind = RP.TomographyAlgorithm == SMART ? RESID_SMART : RESID_SART;
    vector<float> xh, ph;

    for (int frame = 0; frame < RP.NumberOfFrames; frame++) {
        printf("\n=====Frame %d=====\n", frame);
        bool sizeChanged = false;
        if (!LoadFrameImages(CPvec, RP, frame, RS, sizeChanged)) return false;
        if (!built || sizeChanged) {
            if (built) FreeGpu(G);
            double t0 = nowSeconds();
            BuildRays(CPvec, RP, RS);
            AllocateGpu(G, RS, RP);
            built = true;
            printf("Rays built in %.2f s (%d rays, %zu voxels, step %.3g m)\n", nowSeconds() - t0, G.nRays, G.nVox, G.g.step);
            PrintGpuMemory("after allocation");
        }
        //Gains: MAX is computed per frame; REPROJECTION starts from the previous frame's estimate (1 for the first frame)
        if (RP.GainEstimation == GAIN_MAX) autoGain = GainsFromImageMax(RS, CPvec, RP.GainPercentile);
        setGains();
        printf("Camera gains (%s):", gainName[RP.GainEstimation]); for (double g : gain) printf(" %.4f", g); printf("\n");
        CUDA_CHECK(cudaMemcpy(G.b, RS.b.data(), G.nRays * sizeof(float), cudaMemcpyHostToDevice));
        InitializeVolume(G, RS, RP);
        vector<int> order;
        if (sequential) order = RayOrder(RS, RP.PixelOrder, RP.RandomSeed + frame);

        double tStart = nowSeconds();
        auto report = [&](int it) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double t = nowSeconds() - tStart;
            vector<double> rep = ReprojectionError(G, RS, ph);
            Quality q = {NAN, NAN, NAN, NAN};
            if (haveGT) { xh.resize(G.nVox); CUDA_CHECK(cudaMemcpy(xh.data(), G.x, G.nVox * sizeof(float), cudaMemcpyDeviceToHost)); q = ComputeQuality(xh, gt, RP); }
            printf("%s it %3d  t=%7.2fs  Q=%.4f  NRMSE=%.4f  NRMSE(scaled)=%.4f  reproj:", algName[RP.TomographyAlgorithm], it, t, q.Q, q.NRMSE, q.NRMSE_scaled);
            for (double e : rep) printf(" %.4f", e);
            if (RP.GainEstimation != GAIN_NONE) { printf("  gain:"); for (double g : gain) printf(" %.4f", g); }
            printf("\n");
            if (log) {
                fprintf(log, "%d,%d,%.4f,%.6f,%.6f,%.6f,%.6g", frame, it, t, q.Q, q.NRMSE, q.NRMSE_scaled, q.scale);
                for (double e : rep) fprintf(log, ",%.6f", e);
                for (double g : gain) fprintf(log, ",%.6f", g);
                fprintf(log, "\n"); fflush(log);
            }
            tStart += nowSeconds() - tStart - t; //exclude the time spent on diagnostics
        };
        report(0);

        for (int it = 1; it <= RP.ReconstructionIterations; it++) {
            if (sequential) {
                xh.resize(G.nVox);
                CUDA_CHECK(cudaMemcpy(xh.data(), G.x, G.nVox * sizeof(float), cudaMemcpyDeviceToHost));
                SequentialIteration(xh, RS, G.g, order, RP.TomographyAlgorithm, RP.gammaRelaxationFactor, RP.MARTVariant, RP.Positivity);
                CUDA_CHECK(cudaMemcpy(G.x, xh.data(), G.nVox * sizeof(float), cudaMemcpyHostToDevice));
            } else if (RP.SubsetsPerCamera) {
                for (size_t c = 0; c + 1 < RS.camOffset.size(); c++)
                    SimultaneousStep(G, RS.camOffset[c], RS.camOffset[c + 1], kind, (float)RP.gammaRelaxationFactor, RP.Positivity);
            } else SimultaneousStep(G, 0, G.nRays, kind, (float)RP.gammaRelaxationFactor, RP.Positivity);
            if (RP.VolumeBlur > 0 && (it < RP.ReconstructionIterations || RP.BlurLastIteration)) BlurVolume(G, RP.VolumeBlur);
            report(it); //also leaves the reprojection of the current volume in ph
            bool gainStep = RP.GainEstimation == GAIN_REPROJECTION && it < RP.ReconstructionIterations && (RP.GainIterations == 0 || it <= RP.GainIterations);
            if (gainStep) {
                if (UpdateGainsFromReprojection(RS, ph, autoGain)) {
                    setGains();
                    CUDA_CHECK(cudaMemcpy(G.b, RS.b.data(), G.nRays * sizeof(float), cudaMemcpyHostToDevice));
                } else printf("Gain estimation skipped (a camera has no signal inside the box).\n");
            }
            if (RP.SaveEveryIteration && it < RP.ReconstructionIterations) {
                xh.resize(G.nVox); CUDA_CHECK(cudaMemcpy(xh.data(), G.x, G.nVox * sizeof(float), cudaMemcpyDeviceToHost));
                SaveVTK(IterationFileName(FileNameFor(RP.BoxOutputFile, 0, frame), it), xh, RP);
            }
        }
        xh.resize(G.nVox); CUDA_CHECK(cudaMemcpy(xh.data(), G.x, G.nVox * sizeof(float), cudaMemcpyDeviceToHost));
        if (!SaveVTK(FileNameFor(RP.BoxOutputFile, 0, frame), xh, RP)) return false;
        if (RP.GainEstimation != GAIN_NONE) { //ready to paste into a config with RP_GainEstimation NONE
            printf("Final camera gains, frame %d (paste into the config with RP_GainEstimation NONE):\n", frame);
            for (size_t c = 0; c < gain.size(); c++) printf("  CP_ImageGain %zu %.6f\n", c, gain[c]);
        }
        if (RP.SaveReprojections) {
            ReprojectionError(G, RS, ph);
            filesystem::path out(FileNameFor(RP.BoxOutputFile, 0, frame));
            for (size_t c = 0; c + 1 < RS.camOffset.size(); c++) {
                vector<float> img(ph.begin() + RS.camOffset[c], ph.begin() + RS.camOffset[c + 1]);
                string fn = (out.parent_path() / ("Reprojection_Camera_" + to_string(c) + "_F" + to_string(frame) + ".pfm")).string();
                SavePFM(fn, img, RS.width[c], RS.height[c]);
            }
        }
    }
    if (log) fclose(log);
    if (built) FreeGpu(G);
    PrintGpuMemory("at the end");
    return true;
}

void SizesFromConfig(const vector<CameraParameters>& CPvec, RaySet& RS) {
    RS.width.clear(); RS.height.clear();
    for (auto& C : CPvec) { RS.width.push_back(C.ImageWidthPixels); RS.height.push_back(C.ImageHeightPixels); }
}

bool ForwardProject(vector<CameraParameters>& CPvec, TomoParameters& RP) {
    //Projects RP_ForwardVolumeFile (on its own grid) into every camera: for checking the projector against
    //CUDA_Raytracer_R18 and for producing images from any volume (including reconstructions).
    VolumeData V;
    if (!ReadVTK(RP.ForwardVolumeFile, V)) return false;
    double size[3] = {0, 0, 0}, centre[3] = {0, 0, 0};
    VolumeGeometryFromCoords(V, size, centre);
    for (int a = 0; a < 3; a++) {
        if (size[a] <= 0) { printf("Volume %s has no usable coordinates.\n", RP.ForwardVolumeFile.c_str()); return false; }
        RP.BoxGridPoints[a] = V.dims[a]; RP.BoxSize[a] = size[a]; RP.BoxOrigin[a] = centre[a];
    }
    printf("Volume grid %d x %d x %d, size (%g, %g, %g) m, centre (%g, %g, %g) m\n", V.dims[0], V.dims[1], V.dims[2], size[0], size[1], size[2], centre[0], centre[1], centre[2]);
    RaySet RS; SizesFromConfig(CPvec, RS);
    BuildRays(CPvec, RP, RS);
    Gpu G; AllocateGpu(G, RS, RP);
    CUDA_CHECK(cudaMemcpy(G.x, V.Emission.data(), G.nVox * sizeof(float), cudaMemcpyHostToDevice));
    double t0 = nowSeconds();
    Forward(G, 0, G.nRays);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Forward projection of %d rays: %.3f s\n", G.nRays, nowSeconds() - t0);
    vector<float> ph(G.nRays);
    CUDA_CHECK(cudaMemcpy(ph.data(), G.p, G.nRays * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t c = 0; c + 1 < RS.camOffset.size(); c++) {
        vector<float> img(ph.begin() + RS.camOffset[c], ph.begin() + RS.camOffset[c + 1]);
        string fn = FileNameFor(RP.ForwardOutputFile, (int)c, 0);
        SavePFM(fn, img, RS.width[c], RS.height[c]);
        printf("Saved %s\n", fn.c_str());
    }
    FreeGpu(G);
    return true;
}

bool AdjointTest(vector<CameraParameters>& CPvec, TomoParameters& RP) {
    //<A x, y> must equal <x, A^T y> for the back projector to be the exact transpose of the forward projector
    RaySet RS; SizesFromConfig(CPvec, RS);
    BuildRays(CPvec, RP, RS);
    Gpu G; AllocateGpu(G, RS, RP);
    mt19937 rng(RP.RandomSeed); uniform_real_distribution<float> U(0.f, 1.f);
    vector<float> x(G.nVox), y(G.nRays);
    for (auto& v : x) v = U(rng);
    for (auto& v : y) v = U(rng);
    CUDA_CHECK(cudaMemcpy(G.x, x.data(), G.nVox * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.rv, y.data(), G.nRays * sizeof(float), cudaMemcpyHostToDevice));
    Forward(G, 0, G.nRays);
    Back(G, 0, G.nRays, true);
    vector<float> Ax(G.nRays), Aty(G.nVox), colsum(G.nVox);
    CUDA_CHECK(cudaMemcpy(Ax.data(), G.p, G.nRays * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Aty.data(), G.num, G.nVox * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(colsum.data(), G.den, G.nVox * sizeof(float), cudaMemcpyDeviceToHost));
    double l = 0, r = 0, sumL = 0, sumC = 0;
    for (int i = 0; i < G.nRays; i++) { l += (double)Ax[i] * y[i]; sumL += RS.entry[i].w > 0 ? RS.entry[i].w : 0; }
    for (size_t j = 0; j < G.nVox; j++) { r += (double)x[j] * Aty[j]; sumC += colsum[j]; }
    printf("ADJOINT TEST: <Ax,y> = %.9e   <x,A^T y> = %.9e   relative difference = %.3e\n", l, r, fabs(l - r) / fabs(l));
    printf("ROW/COLUMN SUMS: sum of chord lengths = %.9e   sum of column sums = %.9e   relative difference = %.3e\n", sumL, sumC, fabs(sumL - sumC) / sumL);
    FreeGpu(G);
    return true;
}
#pragma endregion

int main(int argc, char** argv) {
    string conf = argc > 1 ? argv[1] : "Arguments.conf";
    printf("CUDA_Tomography_R04 - config '%s'\n", conf.c_str());
    vector<CameraParameters> CPvec; TomoParameters RP;
    if (!ParseInputParameterFile(conf, CPvec, RP)) { printf("Error reading the input file.\n"); return EXIT_FAILURE; }
    for (int a = 0; a < 3; a++) if (RP.BoxGridPoints[a] < 2 || RP.BoxSize[a] <= 0) { printf("Invalid box definition.\n"); return EXIT_FAILURE; }
    int dev = 0; cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s\n", prop.name);
    bool ok;
    try {
        if (RP.Mode == MODE_FORWARD) ok = ForwardProject(CPvec, RP);
        else if (RP.Mode == MODE_ADJOINT_TEST) ok = AdjointTest(CPvec, RP);
        else ok = Reconstruct(CPvec, RP);
    } catch (const exception& e) { printf("Fatal error: %s\n", e.what()); ok = false; }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
