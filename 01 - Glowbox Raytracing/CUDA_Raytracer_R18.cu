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
//R18 - (2026, Claude Code) Bug-fix and validation release. See CHANGES.md for the full, justified list. Summary:
//      * Texture objects instead of texture references (compiles on CUDA 11.x, 12.x and 13.x).
//      * Single, documented voxel convention (CELL-CENTRED, see "Grid convention" below) + RP_BoxOrigin.
//      * Box geometry can be taken from the VTK coordinates; mismatches with the config are reported.
//      * Images are saved as 32-bit float PFM (absolute intensity, no per-image normalization);
//        optional 8-bit BMP previews share ONE scale for all cameras of a frame (scale is logged).
//      * Exact chord integration (entry/exit from the slab test, midpoint rule, no lost partial step).
//      * Intensity is averaged over RaysTracedPerPixel (independent of ray count).
//      * Per-pixel Philox RNG streams (the old code shared 64 states across all blocks -> tiled/correlated noise).
//      * GPU memory leaks fixed (texture arrays were overwritten and never freed).
//      * CUDA error checking everywhere; kernels launched in tiles to avoid the Windows watchdog (TDR).
//      * Robust VTK reader: any field order, emission-only files, float/double, coordinates read.
//      * Robust config parser: comments, blank lines, tabs, CRLF; RP_IORScale defaults to 0.
//      * Output naming via RP_OutputFileName with <Camera>/<Frame>/<IOR> tokens (matches the tomography default).
//      * Refraction: T initialized as n*dir, arc length ds = n*dt in the emission integral, RK4/Euler selectable.
//      * Degenerate camera rotation (camera on the z axis) handled.
//      * Exact software trilinear interpolation (RP_TextureFiltering SOFTWARE, default) or texture-unit filtering (HARDWARE).
//      * Camera geometry file written next to the images.
//
//Compile with (no Visual Studio IDE needed; nvcc uses the MSVC command-line compiler cl.exe as host compiler):
//nvcc CUDA_Raytracer_R18.cu -std=c++17 -O3 -arch=sm_86 -o CudaRaytracer18
//Run with:
//CudaRaytracer18 [ConfigFile]          (default ConfigFile = Arguments.conf)
//
//=====================Grid convention (shared with the tomography code from R18 onwards)=====================
//  The box has size L = (Lx,Ly,Lz), centre O = (Ox,Oy,Oz) and N = (Nx,Ny,Nz) voxels.
//  Voxel spacing d = L/N. Voxel (i,j,k) is a CELL whose centre is at
//        x_i = O.x - L.x/2 + (i + 0.5)*d.x       (same for y,z)
//  The box faces coincide with the outer faces of the outermost voxels. Linear index = i + Nx*(j + Ny*k).
//  Values are trilinearly interpolated between cell centres; within the outermost half voxel the value is
//  clamped to the edge voxel (CUDA cudaAddressModeClamp). This is exactly the native CUDA texture convention,
//  and it is the convention of the X/Y/Z_COORDINATES written by the tomography code's SaveVTK.
//============================================================================================================

#include <iostream>
#include <filesystem>
#include <regex>
#include <fstream>
#include <string>
#include <vector>
#include <iterator>
#include <cstdlib>
#include <curand_kernel.h>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <limits>
#define cimg_display 0        // No need for X11 stuff
#include "CImg.h"

using namespace cimg_library;
using namespace std;
using namespace std::filesystem;

#define PI 3.141592653589793

#define EmissionOnly 0 //Flag to indicate the TraceRays integrator to simulate only emission
#define EmissionAndRefractionRK4 1 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients
#define EmissionAndRefractionEuler 2 //Flag to indicate the TraceRays integrator to simulate index of refraction gradients

#define FILTER_HARDWARE 0 //Texture unit trilinear filtering (fast; interpolation weights are 9-bit fixed point)
#define FILTER_SOFTWARE 1 //Exact single-precision trilinear interpolation from 8 point fetches (default; same speed on an RTX 3060)

#define MaxCameras 256 //Maximum number of cameras possible in the file (256 is already egregious!!)

//Error checking for every CUDA call. Without this, a failed allocation or a kernel killed by the Windows
//watchdog silently produces black/garbage images.
#define CUDA_CHECK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d in %s\n", cudaGetErrorString(err_), __FILE__, __LINE__, #call); \
    exit(EXIT_FAILURE); } } while (0)

// ====================Structure Definitions================
//****note: all units are assumed to be in meters****
#pragma region
struct RendererParameters {
    int NumberOfThreadsPerSide = 8;
    int RaysTracedPerPixel = 100;
    double3 BoxSize = {0.1, 0.1, 0.1}; //Size of the box where 3D data is contained within [m]
    double3 BoxOrigin = {0.0, 0.0, 0.0}; //Centre of the box [m] (R18)
    bool BoxSizeSpecified = false; //If false, the box size is taken from the VTK coordinates (R18)
    bool BoxOriginSpecified = false; //If false, the box centre is taken from the VTK coordinates (R18)
    string BoxDataFile; //Contains the string with the box data file.
    double StepSize; //Step size for integrator
    double3 GridDelta; //Voxel spacing d = L/N (also used for derivative approximation)
    float IOR_Scale = 0; //Stores the current IOR scale when rendering the IOR field
    vector<float> IOR_Scale_List = {0.0f}; //Scaling factors for the IOR field (R18: default {0} instead of an empty list)
    string OutputFileName = "Render_Camera_<Camera>_F<Frame>"; //Output file pattern without extension (R18)
    bool SaveFloatImages = true; //Saves 32-bit float PFM images (R18)
    bool SavePreviewBMP = true; //Saves 8-bit BMP previews with a common scale (R18)
    double PreviewScale = 0.0; //Intensity mapped to 255 in previews. 0 = maximum over all cameras of the frame (R18)
    unsigned long long RandomSeed = 1337; //Seed for lens sampling (R18)
    int RefractionIntegrator = EmissionAndRefractionEuler; //Integrator used when IOR_Scale != 0 (R18)
    int TextureFiltering = FILTER_SOFTWARE; //(R18) exact trilinear by default: same cost as HARDWARE on an RTX 3060 (validation test G) and identical to the tomography forward model
    int TileSize = 256; //Pixels per side of each kernel launch tile (R18)
};

struct CameraParameters { //R18: named struct (a typedef'd unnamed struct with default initializers triggers MSVC C5208)
                int ImageWidthPixels = 1024;
                int ImageHeightPixels = 1024;
                double sensorWidth = 0.015; //Sensor width [m]
                double sensorHeight = 0.015; //Sensor height [m]
                double lensFnumber = 5.6; //F-Number of the lens aperture (f# =f/D)
                double lensZlocation = 0.115; //Distance from lens to camera sensor [m]
                double lensFocalLength = 0.105; //Focal length of the lens [m]
                double3 cameraTarget = {0, 0, 0};  //Position of the camera target
                double3 cameraSensorPosition = {1.25, 0.1, 0.4}; //Position of the camera sensor (looking at target) {1.1, 0.5, -0.55}
                double cameraRotationMatrix[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}}; //Initializes rotation matrix to identity
               }; // Structure to define the camera parameters; initializes to default values

struct BoxContents {
    int3 BoxGridSize = {0, 0, 0}; // Number of data points in the box
    long long totalBoxElements = 0; //Total number of elements in the box.
    vector<float> IOR_Field; //Stores the 3D data with the IOR field in the CPU memory
    vector<float> Emission_Field; //Stores the 3D data with the emission field in the CPU memory
    vector<double> CoordX, CoordY, CoordZ; //Coordinates stored in the VTK file (R18)
};

//Everything the kernel needs, passed by value (R18). Replaces the cudaMalloc'ed RendererParameters/IntegratorMode copies.
struct KernelParams {
    double3 BoxMin, BoxMax;
    int3 GridSize;
    double3 GridDelta;
    double StepSize;
    float IOR_Scale;
    int IntegratorMode;
    int RaysPerPixel;
    int Filtering;
    unsigned long long Seed;
    unsigned long long RngSubsequenceOffset;
    int TileX0, TileY0, TileX1, TileY1;
    cudaTextureObject_t EmissionTex;
    cudaTextureObject_t IORTex;
};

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
    //Note the specific implementation here rotates the Z axis [0;0;1] such that it points towards the camera view. That's because the lens ray tracing was done such that the z axis is the lens axis.
    //Column 2 of the matrix is the unit vector from the target to the sensor.

    double norm_csp;
    double3 deltaV, csp; //csp is the "b" vector in the Matlab code.

    deltaV = SubtractVectors(CP.cameraTarget,CP.cameraSensorPosition);
    norm_csp = Norm(deltaV);
    if (norm_csp <= 0) {
        printf("Error: camera sensor position coincides with the camera target. Aborting.\n");
        exit(EXIT_FAILURE);
    }
    csp.x=(CP.cameraSensorPosition.x-CP.cameraTarget.x)/norm_csp; csp.y=(CP.cameraSensorPosition.y-CP.cameraTarget.y)/norm_csp; csp.z=(CP.cameraSensorPosition.z-CP.cameraTarget.z)/norm_csp; //Unit vector pointing from target to sensor

    double denom = csp.x*csp.x + csp.y*csp.y;
    if (denom < 1e-12) {
        //R18: camera exactly on the z axis. The general formula divides by zero (NaN image).
        //z axis already points along csp (identity) or must be flipped (180 deg rotation about x).
        double s = (csp.z > 0) ? 1.0 : -1.0;
        double M[3][3] = {{1,0,0},{0,s,0},{0,0,s}};
        memcpy(CP.cameraRotationMatrix, M, sizeof(M));
        return;
    }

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

string toLower(string s) {
    transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)tolower(c); });
    return s;
}

string trim(const string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

vector<string> splitWhitespace(const string& text) {
    //R18: splits on any run of spaces/tabs (the old split(' ') produced empty tokens for double spaces and
    //kept '\r' from CRLF files inside the last token).
    vector<string> tokens; istringstream iss(text); string w;
    while (iss >> w) tokens.push_back(w);
    return tokens;
}

string stripComment(const string& line) {
    //R18: removes '//' comments (at the start or preceded by whitespace) and lines starting with '#'.
    string s = line;
    if (!s.empty() && s.back() == '\r') s.pop_back();
    string t = trim(s);
    if (t.rfind("#", 0) == 0 || t.rfind("//", 0) == 0) return "";
    for (size_t p = s.find("//"); p != string::npos; p = s.find("//", p + 2)) {
        if (p > 0 && (s[p - 1] == ' ' || s[p - 1] == '\t')) { s = s.substr(0, p); break; }
    }
    return trim(s);
}

bool IsCameraIndexWithinRange(int SelectedCamera, vector<CameraParameters>& CPvec, int lineNumber){
    //Auxiliary function to determine if input text file is correct
    if(SelectedCamera < 0) {
        printf("Error in line #%d: Camera index cannot be less than zero. Ignoring line. \n", lineNumber);
        return false;
    }else if(SelectedCamera >= (int) CPvec.size()){
        printf("Error in line #%d: Camera index cannot be greater than the number of cameras (%zu). Ignoring line. \n", lineNumber, CPvec.size());
        return false;
    }else{
        return true;
    }
}

bool replaceAllCaseInsensitive(string& str, const string& from, const string& to) {
    //R18: replaces every occurrence of 'from' regardless of case (so <Frame>, <frame>, <FRAME> all work).
    bool found = false; string lowStr = toLower(str); string lowFrom = toLower(from);
    size_t pos = lowStr.find(lowFrom);
    while (pos != string::npos) {
        str.replace(pos, from.length(), to);
        lowStr.replace(pos, from.length(), to);
        found = true;
        pos = lowStr.find(lowFrom, pos + to.length());
    }
    return found;
}

string escapeRegex(const string& s) {
    //R18: escapes regex metacharacters so file names with '.', '(', '+', etc. are matched literally.
    static const regex special(R"([.^$|()\[\]{}*+?\\])");
    return regex_replace(s, special, R"(\$&)");
}

template <typename T>
bool readBigEndianBlock(ifstream& f, long long count, vector<float>* out) {
    //Reads 'count' big-endian values of type T (float or double). If out == nullptr the data is skipped.
    if (out == nullptr) {
        f.seekg((streamoff)(count * (long long)sizeof(T)), ios::cur);
        return (bool)f;
    }
    out->resize(count);
    const long long chunk = 1 << 20;
    vector<char> buf(chunk * sizeof(T));
    for (long long done = 0; done < count; done += chunk) {
        long long n = min(chunk, count - done);
        f.read(buf.data(), n * sizeof(T));
        if (!f) return false;
        for (long long i = 0; i < n; i++) {
            char* p = &buf[i * sizeof(T)];
            reverse(p, p + sizeof(T)); //big-endian -> little-endian
            T v; memcpy(&v, p, sizeof(T));
            (*out)[done + i] = (float)v;
        }
    }
    return true;
}

bool ReadVTK(const string& fileName, BoxContents& VTK_Contents, bool needIOR){
    //R18: rewritten reader. Reads a legacy VTK v2.0, BINARY (big-endian), RECTILINEAR_GRID file.
    //Supported: any number/order of SCALARS sections (EMISSION is required; IOR is read only if needIOR),
    //float or double data, emission-only files (as written by the tomography code), X/Y/Z coordinates.
    //Old reader: hung forever on emission-only files, printed std::string with %s (undefined behaviour) and
    //searched for 'SCALARS' byte-by-byte inside the binary data.

    ifstream fileRead(fileName, std::ios::binary);
    if (!fileRead) {
        printf("Unable to open box data file '%s'!\n", fileName.c_str());
        return false;
    }
    auto readLine = [&](string& s) -> bool {
        if (!getline(fileRead, s)) return false;
        if (!s.empty() && s.back() == '\r') s.pop_back();
        return true;
    };
    string currentLine;

    //Line 1: File header
    readLine(currentLine);
    if (toLower(currentLine).find("vtk") == string::npos) {
        printf("Incompatible file header! Header must contain the word 'vtk'.\n");
        return false;
    }
    readLine(currentLine); //Line 2: File description (irrelevant)
    readLine(currentLine); //Line 3: Binary/ASCII
    if (!iequals(trim(currentLine), "binary")) {
        printf("Binary flag is not set! Line [3] should read 'BINARY'.\n");
        return false;
    }
    readLine(currentLine); //Line 4: Rectilinear grid flag
    vector<string> words = splitWhitespace(currentLine);
    if (words.size() < 2 || !(iequals(words[0], "dataset") && iequals(words[1], "rectilinear_grid"))) {
        printf("Line [4] should read 'DATASET RECTILINEAR_GRID'.\n");
        return false;
    }

    int xDim = 0, yDim = 0, zDim = 0;
    bool emissionFound = false, iorFound = false;
    while (readLine(currentLine)) {
        words = splitWhitespace(currentLine);
        if (words.empty()) continue; //newline after a binary block
        string key = toLower(words[0]);
        if (key == "dimensions") {
            if (words.size() < 4) { printf("DIMENSIONS needs 3 arguments.\n"); return false; }
            xDim = stoi(words[1]); yDim = stoi(words[2]); zDim = stoi(words[3]);
            VTK_Contents.BoxGridSize = {xDim, yDim, zDim};
            VTK_Contents.totalBoxElements = (long long)xDim * (long long)yDim * (long long)zDim; //R18: was int*int*int (overflow > 1290^3)
            printf("Grid dimensions: %d x %d x %d.\n", xDim, yDim, zDim);
        } else if (key == "x_coordinates" || key == "y_coordinates" || key == "z_coordinates") {
            if (words.size() < 3) { printf("Malformed coordinates line '%s'.\n", currentLine.c_str()); return false; }
            long long n = stoll(words[1]); string type = toLower(words[2]);
            vector<float> c;
            bool ok = (type == "double") ? readBigEndianBlock<double>(fileRead, n, &c) : readBigEndianBlock<float>(fileRead, n, &c);
            if (!ok) { printf("Unexpected end of file while reading coordinates.\n"); return false; }
            vector<double>& dst = (key[0] == 'x') ? VTK_Contents.CoordX : (key[0] == 'y') ? VTK_Contents.CoordY : VTK_Contents.CoordZ;
            dst.assign(c.begin(), c.end());
        } else if (key == "point_data") {
            long long n = stoll(words[1]);
            if (n != VTK_Contents.totalBoxElements) { printf("POINT_DATA (%lld) does not match DIMENSIONS (%lld).\n", n, VTK_Contents.totalBoxElements); return false; }
        } else if (key == "scalars") {
            if (words.size() < 3) { printf("Malformed SCALARS line '%s'.\n", currentLine.c_str()); return false; }
            string name = toLower(words[1]); string type = toLower(words[2]);
            if (words.size() >= 4 && stoi(words[3]) != 1) { printf("Only single-component SCALARS are supported.\n"); return false; }
            //Next non-empty line must be LOOKUP_TABLE
            do { if (!readLine(currentLine)) { printf("Unexpected end of file after SCALARS.\n"); return false; } } while (trim(currentLine).empty());
            if (toLower(currentLine).find("lookup_table") == string::npos) { printf("Expected LOOKUP_TABLE after SCALARS.\n"); return false; }

            vector<float>* dst = nullptr;
            if (name == "emission") { dst = &VTK_Contents.Emission_Field; emissionFound = true; }
            else if (name == "ior") {
                if (needIOR) { dst = &VTK_Contents.IOR_Field; iorFound = true; }
                else printf("IOR field present but all IOR scales are zero. Skipping IOR field.\n");
            } else printf("Skipping unrecognized scalar field '%s' (valid: EMISSION, IOR).\n", words[1].c_str());

            printf("%s field '%s'...\n", dst ? "Reading" : "Skipping", words[1].c_str());
            bool ok = (type == "double") ? readBigEndianBlock<double>(fileRead, VTK_Contents.totalBoxElements, dst)
                                         : readBigEndianBlock<float>(fileRead, VTK_Contents.totalBoxElements, dst);
            if (!ok) { printf("Unexpected end of file while reading field '%s'.\n", words[1].c_str()); return false; }
        } else {
            printf("Unsupported VTK section '%s'. Aborting.\n", words[0].c_str());
            return false;
        }
    }

    if (!emissionFound) { printf("Error: the VTK file has no EMISSION field.\n"); return false; }
    if (needIOR && !iorFound) { printf("Error: a nonzero RP_IORScale was requested but the VTK file has no IOR field.\n"); return false; }
    return true;
}

bool BoxFromCoordinates(const vector<double>& c, int N, double& size, double& centre) {
    //R18: infers the box size and centre from cell-centre coordinates (see grid convention at the top).
    if ((int)c.size() != N || N < 2) return false;
    double d = (c[N - 1] - c[0]) / (N - 1);
    double maxDev = 0;
    for (int i = 0; i < N - 1; i++) maxDev = max(maxDev, fabs((c[i + 1] - c[i]) - d));
    if (maxDev > 1e-3 * fabs(d)) printf("Warning: VTK coordinates are not uniformly spaced (max deviation %.3g of the spacing). The renderer assumes a uniform grid.\n", maxDev / fabs(d));
    size = N * fabs(d);
    centre = 0.5 * (c[0] + c[N - 1]);
    return true;
}

void ResolveBoxGeometry(RendererParameters& RP, const BoxContents& B) {
    //R18: chooses the box size/centre. Config values win; otherwise the VTK coordinates are used.
    //Any disagreement larger than 1% of a voxel is reported, since it shifts/scales the rendered object.
    double3 sizeV = RP.BoxSize, originV = RP.BoxOrigin;
    bool okx, oky, okz;
    okx = BoxFromCoordinates(B.CoordX, B.BoxGridSize.x, sizeV.x, originV.x);
    oky = BoxFromCoordinates(B.CoordY, B.BoxGridSize.y, sizeV.y, originV.y);
    okz = BoxFromCoordinates(B.CoordZ, B.BoxGridSize.z, sizeV.z, originV.z);
    bool okV = okx && oky && okz;

    if (!RP.BoxSizeSpecified) {
        if (!okV) { printf("Error: RP_BoxSize not given and it cannot be inferred from the VTK coordinates.\n"); exit(EXIT_FAILURE); }
        RP.BoxSize = sizeV;
        printf("Box size taken from VTK coordinates: [%g, %g, %g] m\n", RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z);
    }
    if (!RP.BoxOriginSpecified) {
        if (okV) {
            RP.BoxOrigin = originV;
            printf("Box centre taken from VTK coordinates: [%g, %g, %g] m\n", RP.BoxOrigin.x, RP.BoxOrigin.y, RP.BoxOrigin.z);
        } else printf("Box centre: [0, 0, 0] m (default)\n");
    }
    if (okV) {
        double3 d = {RP.BoxSize.x / B.BoxGridSize.x, RP.BoxSize.y / B.BoxGridSize.y, RP.BoxSize.z / B.BoxGridSize.z};
        double ds = max(max(fabs(sizeV.x - RP.BoxSize.x) / d.x, fabs(sizeV.y - RP.BoxSize.y) / d.y), fabs(sizeV.z - RP.BoxSize.z) / d.z);
        double dO = max(max(fabs(originV.x - RP.BoxOrigin.x) / d.x, fabs(originV.y - RP.BoxOrigin.y) / d.y), fabs(originV.z - RP.BoxOrigin.z) / d.z);
        if (ds > 0.01 || dO > 0.01) {
            printf("WARNING: the box geometry in the config differs from the VTK coordinates (size by up to %.3f voxels, centre by up to %.3f voxels).\n", ds, dO);
            printf("         VTK (cell-centred) size [%g %g %g], centre [%g %g %g]; using size [%g %g %g], centre [%g %g %g].\n",
                   sizeV.x, sizeV.y, sizeV.z, originV.x, originV.y, originV.z, RP.BoxSize.x, RP.BoxSize.y, RP.BoxSize.z, RP.BoxOrigin.x, RP.BoxOrigin.y, RP.BoxOrigin.z);
        }
    }
}

bool parseDouble3(const vector<string>& w, size_t first, double3& out) {
    //Parses either 1 value (cube) or 3 values starting at w[first]
    size_t n = w.size() - first;
    if (n == 1) { double v = stod(w[first]); out = {v, v, v}; return true; }
    if (n >= 3) { out = {stod(w[first]), stod(w[first + 1]), stod(w[first + 2])}; return true; }
    return false;
}

bool ParseInputParameterFile(string fileName, vector<CameraParameters>& CPvec, RendererParameters& RP){
    //This function reads the input parameter file, which initializes the renderer parameters as well as the camera parameters.
    //Input file has the following format:
    //PPPPPP XX YYYYY
    //where PPPPPP is the parameter name, XX is the camera referenced (start at 0) and YYYYY is the parameter value.
    //The first (non-comment) line of the input file must contain: Glowbox_CameraCount YY.
    //R18: comments ('//' or '#'), blank lines, tabs and CRLF line endings are accepted; the repetitive
    //per-parameter branches were replaced by small tables (same parameter names and semantics as R17).

    ifstream fileRead(fileName, ifstream::in);
    if (!fileRead) {
        printf("Unable to open input file '%s'!\n", fileName.c_str());
        return false;
    }

    //Camera parameters: name -> setter(camera, tokens). Each takes the camera index as the first argument.
    struct CamParam { int nArgs; void (*set)(CameraParameters&, const vector<string>&); };
    const vector<pair<string, CamParam>> camParams = {
        {"CP_ImageWidthPixels",     {1, [](CameraParameters& C, const vector<string>& w) { C.ImageWidthPixels = stoi(w[2]); }}},
        {"CP_ImageHeightPixels",    {1, [](CameraParameters& C, const vector<string>& w) { C.ImageHeightPixels = stoi(w[2]); }}},
        {"CP_sensorWidth",          {1, [](CameraParameters& C, const vector<string>& w) { C.sensorWidth = stod(w[2]); }}},
        {"CP_sensorHeight",         {1, [](CameraParameters& C, const vector<string>& w) { C.sensorHeight = stod(w[2]); }}},
        {"CP_lensFnumber",          {1, [](CameraParameters& C, const vector<string>& w) { C.lensFnumber = stod(w[2]); }}},
        {"CP_lensZlocation",        {1, [](CameraParameters& C, const vector<string>& w) { C.lensZlocation = stod(w[2]); }}},
        {"CP_lensFocalLength",      {1, [](CameraParameters& C, const vector<string>& w) { C.lensFocalLength = stod(w[2]); }}},
        {"CP_cameraTarget",         {3, [](CameraParameters& C, const vector<string>& w) { C.cameraTarget = {stod(w[2]), stod(w[3]), stod(w[4])}; }}},
        {"CP_cameraSensorPosition", {3, [](CameraParameters& C, const vector<string>& w) { C.cameraSensorPosition = {stod(w[2]), stod(w[3]), stod(w[4])}; }}},
    };

    string rawLine;
    int lineNumber = 0;
    bool headerRead = false;
    while (getline(fileRead, rawLine))
    {
        lineNumber++;
        string currentLine = stripComment(rawLine);
        if (currentLine.empty()) continue;
        vector<string> words = splitWhitespace(currentLine);
        printf("===line #%d: %s===\n", lineNumber, currentLine.c_str());

        try {
            if (!headerRead) {
                //First line must define the number of cameras.
                if (words[0] != "Glowbox_CameraCount" || words.size() < 2) {
                    printf("Incorrect file header. First line must be 'Glowbox_CameraCount YY' (YY = number of cameras). \n");
                    return false;
                }
                int CamCount = stoi(words[1]);
                if (CamCount <= 0 || CamCount > MaxCameras) {
                    printf("File header specifies %d cameras; must be between 1 and %d. Aborting. \n", CamCount, MaxCameras);
                    return false;
                }
                CPvec.assign(CamCount, CameraParameters());
                printf("Integer number of cameras: %d. \n", CamCount);
                headerRead = true;
                continue;
            }

            const string& key = words[0];
            auto cam = find_if(camParams.begin(), camParams.end(), [&](const pair<string, CamParam>& p) { return p.first == key; });
            if (cam != camParams.end()) {
                if ((int)words.size() < 2 + cam->second.nArgs) {
                    printf("Error in line #%d: Not enough arguments (%d required). \n", lineNumber, 1 + cam->second.nArgs);
                    continue;
                }
                int SelectedCamera = stoi(words[1]);
                if (IsCameraIndexWithinRange(SelectedCamera, CPvec, lineNumber)) {
                    cam->second.set(CPvec[SelectedCamera], words);
                    printf("Cameras[%d].%s set.\n", SelectedCamera, key.c_str() + 3);
                }
            } else if (key == "RP_NumberOfThreadsPerSide" && words.size() >= 2) {
                RP.NumberOfThreadsPerSide = stoi(words[1]);
                if (RP.NumberOfThreadsPerSide < 1 || RP.NumberOfThreadsPerSide > 32) {
                    printf("RP_NumberOfThreadsPerSide must be 1..32 (max 1024 threads per block). Using 8.\n");
                    RP.NumberOfThreadsPerSide = 8;
                }
            } else if (key == "RP_RaysTracedPerPixel" && words.size() >= 2) {
                RP.RaysTracedPerPixel = max(1, stoi(words[1]));
            } else if (key == "RP_BoxSize") {
                if (parseDouble3(words, 1, RP.BoxSize)) RP.BoxSizeSpecified = true;
                else printf("Error in line #%d: Either provide 1 argument for cube box or 3 for rectangular box. \n", lineNumber);
            } else if (key == "RP_BoxOrigin") {
                if (parseDouble3(words, 1, RP.BoxOrigin)) RP.BoxOriginSpecified = true;
                else printf("Error in line #%d: Either provide 1 argument or 3 arguments. \n", lineNumber);
            } else if (key == "RP_BoxDataFile" && words.size() >= 2) {
                //Entire remainder of the line (file paths may contain spaces)
                RP.BoxDataFile = trim(currentLine.substr(currentLine.find("RP_BoxDataFile") + 14));
            } else if (key == "RP_IORScale" && words.size() >= 2) {
                RP.IOR_Scale_List.clear();
                for (size_t i = 1; i < words.size(); i++) RP.IOR_Scale_List.push_back(stof(words[i]));
            } else if (key == "RP_OutputFileName" && words.size() >= 2) {
                RP.OutputFileName = trim(currentLine.substr(currentLine.find("RP_OutputFileName") + 17));
            } else if (key == "RP_SaveFloatImages" && words.size() >= 2) {
                RP.SaveFloatImages = stoi(words[1]) != 0;
            } else if (key == "RP_SavePreviewBMP" && words.size() >= 2) {
                RP.SavePreviewBMP = stoi(words[1]) != 0;
            } else if (key == "RP_PreviewScale" && words.size() >= 2) {
                RP.PreviewScale = stod(words[1]);
            } else if (key == "RP_RandomSeed" && words.size() >= 2) {
                RP.RandomSeed = stoull(words[1]);
            } else if (key == "RP_TileSize" && words.size() >= 2) {
                RP.TileSize = max(16, stoi(words[1]));
            } else if (key == "RP_RefractionIntegrator" && words.size() >= 2) {
                if (iequals(words[1], "RK4")) RP.RefractionIntegrator = EmissionAndRefractionRK4;
                else if (iequals(words[1], "EULER")) RP.RefractionIntegrator = EmissionAndRefractionEuler;
                else printf("Error in line #%d: RP_RefractionIntegrator must be EULER or RK4.\n", lineNumber);
            } else if (key == "RP_TextureFiltering" && words.size() >= 2) {
                if (iequals(words[1], "HARDWARE")) RP.TextureFiltering = FILTER_HARDWARE;
                else if (iequals(words[1], "SOFTWARE")) RP.TextureFiltering = FILTER_SOFTWARE;
                else printf("Error in line #%d: RP_TextureFiltering must be HARDWARE or SOFTWARE.\n", lineNumber);
            } else {
                printf("This parameter was not recognized (or has too few arguments). Ignoring line #%d. \n", lineNumber);
            }
        } catch (const exception& e) {
            printf("Error in line #%d: could not parse a number (%s). Ignoring line.\n", lineNumber, e.what());
        }
    }

    if (!headerRead) { printf("Input file is empty.\n"); return false; }
    if (RP.BoxDataFile.empty()) { printf("RP_BoxDataFile was not specified.\n"); return false; }
    printf("IOR_Scale_List = "); for (float v : RP.IOR_Scale_List) printf("%f ", v); printf("\n");
    return true;
}

#pragma endregion

// ====================GPU CUDA Function Kernels================
#pragma region
__device__ bool intersectBox(double3 o, double3 d, double3 bmin, double3 bmax, double& tNear, double& tFar) {
    //R18: slab test returning both the entry and the exit distance. The old version returned only the entry
    //distance (0 meaning 'miss', which also discarded rays starting inside the box), and divided by zero for
    //axis-aligned rays.
    tNear = -1e300; tFar = 1e300;
    double oc[3] = {o.x, o.y, o.z}, dc[3] = {d.x, d.y, d.z}, lo[3] = {bmin.x, bmin.y, bmin.z}, hi[3] = {bmax.x, bmax.y, bmax.z};
    for (int a = 0; a < 3; a++) {
        if (fabs(dc[a]) < 1e-300) {
            if (oc[a] < lo[a] || oc[a] > hi[a]) return false;
        } else {
            double t1 = (lo[a] - oc[a]) / dc[a], t2 = (hi[a] - oc[a]) / dc[a];
            if (t1 > t2) { double tmp = t1; t1 = t2; t2 = tmp; }
            tNear = fmax(tNear, t1); tFar = fmin(tFar, t2);
        }
    }
    return tFar > fmax(tNear, 0.0);
}

__device__ float exitDistance(float3 p, float3 u, const KernelParams& KP) {
    //Distance from p (inside the box) along unit vector u to the box boundary.
    float t = 1e30f;
    float pc[3] = {p.x, p.y, p.z}, uc[3] = {u.x, u.y, u.z};
    float lo[3] = {(float)KP.BoxMin.x, (float)KP.BoxMin.y, (float)KP.BoxMin.z}, hi[3] = {(float)KP.BoxMax.x, (float)KP.BoxMax.y, (float)KP.BoxMax.z};
    for (int a = 0; a < 3; a++) {
        if (uc[a] > 0) t = fminf(t, (hi[a] - pc[a]) / uc[a]);
        else if (uc[a] < 0) t = fminf(t, (lo[a] - pc[a]) / uc[a]);
    }
    return t;
}

__device__ __forceinline__ float sampleVolume(cudaTextureObject_t tex, float3 p, const KernelParams& KP) {
    //Samples a volume at world position p using the CELL-CENTRED convention (header of this file).
    //Unnormalized texel coordinate u = (p - BoxMin)/d; CUDA linear filtering puts texel i at u = i + 0.5,
    //which is exactly the centre of voxel i.
    float ux = (float)((p.x - KP.BoxMin.x) / KP.GridDelta.x);
    float uy = (float)((p.y - KP.BoxMin.y) / KP.GridDelta.y);
    float uz = (float)((p.z - KP.BoxMin.z) / KP.GridDelta.z);
    if (KP.Filtering == FILTER_HARDWARE) {
        return tex3D<float>(tex, ux, uy, uz);
    }
    //Exact trilinear interpolation (texture created with point filtering + clamp, so out-of-range indices
    //clamp to the edge voxel exactly like the hardware path).
    float fx = ux - 0.5f, fy = uy - 0.5f, fz = uz - 0.5f;
    float x0 = floorf(fx), y0 = floorf(fy), z0 = floorf(fz);
    float wx = fx - x0, wy = fy - y0, wz = fz - z0;
    float cx0 = x0 + 0.5f, cy0 = y0 + 0.5f, cz0 = z0 + 0.5f;
    float c000 = tex3D<float>(tex, cx0, cy0, cz0),          c100 = tex3D<float>(tex, cx0 + 1, cy0, cz0);
    float c010 = tex3D<float>(tex, cx0, cy0 + 1, cz0),      c110 = tex3D<float>(tex, cx0 + 1, cy0 + 1, cz0);
    float c001 = tex3D<float>(tex, cx0, cy0, cz0 + 1),      c101 = tex3D<float>(tex, cx0 + 1, cy0, cz0 + 1);
    float c011 = tex3D<float>(tex, cx0, cy0 + 1, cz0 + 1),  c111 = tex3D<float>(tex, cx0 + 1, cy0 + 1, cz0 + 1);
    float c00 = c000 + wx * (c100 - c000), c10 = c010 + wx * (c110 - c010);
    float c01 = c001 + wx * (c101 - c001), c11 = c011 + wx * (c111 - c011);
    float c0 = c00 + wy * (c10 - c00), c1 = c01 + wy * (c11 - c01);
    return c0 + wz * (c1 - c0);
}

__device__ float compute_n(float3 Coords, const KernelParams& KP){
    // This function will compute n (the index of refraction) at the cell.
    return 1.0f + KP.IOR_Scale * sampleVolume(KP.IORTex, Coords, KP);
}

__device__ float3 compute_Dfn_nGradn(float3 Coords, const KernelParams& KP){
    // This function will compute the D function in Sharma's paper. (i.e., n*grad(n)); central differences of one voxel spacing
    float3 Dfn;
    float dx = (float)KP.GridDelta.x, dy = (float)KP.GridDelta.y, dz = (float)KP.GridDelta.z;
    float ior_val = compute_n(Coords, KP);
    float gx = KP.IOR_Scale * (sampleVolume(KP.IORTex, make_float3(Coords.x + dx, Coords.y, Coords.z), KP) - sampleVolume(KP.IORTex, make_float3(Coords.x - dx, Coords.y, Coords.z), KP)) / (2 * dx);
    float gy = KP.IOR_Scale * (sampleVolume(KP.IORTex, make_float3(Coords.x, Coords.y + dy, Coords.z), KP) - sampleVolume(KP.IORTex, make_float3(Coords.x, Coords.y - dy, Coords.z), KP)) / (2 * dy);
    float gz = KP.IOR_Scale * (sampleVolume(KP.IORTex, make_float3(Coords.x, Coords.y, Coords.z + dz), KP) - sampleVolume(KP.IORTex, make_float3(Coords.x, Coords.y, Coords.z - dz), KP)) / (2 * dz);
    Dfn.x = ior_val * gx; Dfn.y = ior_val * gy; Dfn.z = ior_val * gz;
    return Dfn;
}

__device__ void generateRay(const CameraParameters& CP, int xPixel, int yPixel, double rayx2, double rayy2, double3& ray_rot, double3& rayDir_rot) {
    //Ray from the centre of pixel (xPixel,yPixel) through the lens point (rayx2, rayy2) (thin lens, paraxial transfer matrix).
    //Physics unchanged from R17.
    double rayx1 = ((((double) xPixel+0.5)/(CP.ImageWidthPixels))-0.5) * (CP.sensorWidth); //Adds 0.5 to the pixel (x,y) indices to consider the physical center of the pixel
    double rayy1 = ((((double) yPixel+0.5)/(CP.ImageHeightPixels))-0.5) * (CP.sensorHeight);
    double rayPhi1 = (rayx2 - rayx1) / (CP.lensZlocation); //Ray angles at the sensor
    double rayTheta1 = (rayy2 - rayy1) / (CP.lensZlocation);
    double rayx3 = rayx2, rayy3 = rayy2; //Ray positions at the lens
    double rayPhi3 = rayPhi1 - rayx2/(CP.lensFocalLength); //Thin lens: ray angles at the lens (image side)
    double rayTheta3 = rayTheta1 - rayy2/(CP.lensFocalLength);

    //Now we know the ray angles in the camera axis reference frame, we need to translate to the world coordinate system.
    ray_rot.x = -(CP.cameraRotationMatrix[0][0]*rayx3 + CP.cameraRotationMatrix[0][1]*rayy3 + CP.cameraRotationMatrix[0][2]*CP.lensZlocation) + CP.cameraSensorPosition.x;
    ray_rot.y = -(CP.cameraRotationMatrix[1][0]*rayx3 + CP.cameraRotationMatrix[1][1]*rayy3 + CP.cameraRotationMatrix[1][2]*CP.lensZlocation) + CP.cameraSensorPosition.y;
    ray_rot.z = -(CP.cameraRotationMatrix[2][0]*rayx3 + CP.cameraRotationMatrix[2][1]*rayy3 + CP.cameraRotationMatrix[2][2]*CP.lensZlocation) + CP.cameraSensorPosition.z;
    rayDir_rot.x = -(CP.cameraRotationMatrix[0][0]*rayPhi3 + CP.cameraRotationMatrix[0][1]*rayTheta3 + CP.cameraRotationMatrix[0][2]);
    rayDir_rot.y = -(CP.cameraRotationMatrix[1][0]*rayPhi3 + CP.cameraRotationMatrix[1][1]*rayTheta3 + CP.cameraRotationMatrix[1][2]);
    rayDir_rot.z = -(CP.cameraRotationMatrix[2][0]*rayPhi3 + CP.cameraRotationMatrix[2][1]*rayTheta3 + CP.cameraRotationMatrix[2][2]);
    double DirLength = Norm(rayDir_rot);
    rayDir_rot.x /= DirLength; rayDir_rot.y /= DirLength; rayDir_rot.z /= DirLength;
}

__device__ float integrateStraight(double3 o, double3 d, double tNear, double tFar, const KernelParams& KP) {
    //R18: exact chord integration of the emission along a straight ray. The chord [t0, tFar] is split into
    //an integer number of equal steps (h <= StepSize) and sampled at the step midpoints (midpoint rule).
    //R17 used a left Riemann sum that stopped at the first sample outside the box, dropping up to one step of
    //path length per ray (visible as noise/aliasing proportional to the emission at the exit face).
    double t0 = fmax(tNear, 0.0);
    double len = tFar - t0;
    int nSteps = max(1, (int)ceil(len / KP.StepSize));
    float h = (float)(len / nSteps);
    float3 e0 = make_float3((float)(o.x + t0 * d.x), (float)(o.y + t0 * d.y), (float)(o.z + t0 * d.z));
    float3 df = make_float3((float)d.x, (float)d.y, (float)d.z);
    float acc = 0.0f;
    for (int i = 0; i < nSteps; i++) {
        float t = (i + 0.5f) * h; //position recomputed from the entry point (no accumulated round-off)
        acc += sampleVolume(KP.EmissionTex, make_float3(e0.x + t * df.x, e0.y + t * df.y, e0.z + t * df.z), KP);
    }
    return acc * h;
}

__device__ float integrateRefracting(double3 o, double3 d, double tNear, const KernelParams& KP) {
    //Emission integration along a ray bent by index-of-refraction gradients (Sharma et al. 1982).
    //Sharma's variables: dR/dt = T, dT/dt = n grad(n), with T = n dR/ds, so |dR/dt| = n and ds = n dt.
    //R18 changes: (1) T starts as n(entry)*dir (R17 used dir, i.e. assumed n = 1 at the entry point);
    //(2) emission is weighted by the arc length ds = n dt (R17 used dt);
    //(3) the last step is clipped at the box boundary; (4) an iteration cap prevents endless loops.
    double t0 = fmax(tNear, 0.0);
    float3 R = make_float3((float)(o.x + t0 * d.x), (float)(o.y + t0 * d.y), (float)(o.z + t0 * d.z));
    float n0 = compute_n(R, KP);
    float3 T = make_float3(n0 * (float)d.x, n0 * (float)d.y, n0 * (float)d.z);
    float h = (float)(KP.StepSize / n0); //parameter step such that the spatial step is ~StepSize
    float acc = 0.0f;
    int maxIter = 20 * (KP.GridSize.x + KP.GridSize.y + KP.GridSize.z) * (int)ceil(KP.GridDelta.x / KP.StepSize + 1);
    for (int it = 0; it < maxIter; it++) {
        float nT = sqrtf(T.x * T.x + T.y * T.y + T.z * T.z); //= n
        float3 u = make_float3(T.x / nT, T.y / nT, T.z / nT);
        float sExit = exitDistance(R, u, KP);
        if (sExit <= 0.0f) break;
        float ds = nT * h; //arc length of one full step
        if (ds >= sExit) {
            //Last (partial) step: straight segment to the boundary, midpoint sample
            acc += sampleVolume(KP.EmissionTex, make_float3(R.x + 0.5f * sExit * u.x, R.y + 0.5f * sExit * u.y, R.z + 0.5f * sExit * u.z), KP) * sExit;
            break;
        }
        acc += sampleVolume(KP.EmissionTex, make_float3(R.x + 0.5f * ds * u.x, R.y + 0.5f * ds * u.y, R.z + 0.5f * ds * u.z), KP) * ds;

        if (KP.IntegratorMode == EmissionAndRefractionRK4) {
            //Computes the vectors A, B, C in eq. 13 of Sharma et al.
            float3 A, B, C, D, tempR, tempD;
            D = compute_Dfn_nGradn(R, KP);
            A = make_float3(D.x * h, D.y * h, D.z * h);
            tempR = make_float3(R.x + h * T.x / 2 + A.x * h / 8, R.y + h * T.y / 2 + A.y * h / 8, R.z + h * T.z / 2 + A.z * h / 8);
            tempD = compute_Dfn_nGradn(tempR, KP);
            B = make_float3(tempD.x * h, tempD.y * h, tempD.z * h);
            tempR = make_float3(R.x + h * T.x + B.x * h / 2, R.y + h * T.y + B.y * h / 2, R.z + h * T.z + B.z * h / 2);
            tempD = compute_Dfn_nGradn(tempR, KP);
            C = make_float3(tempD.x * h, tempD.y * h, tempD.z * h);
            R.x += h * (T.x + (A.x + 2 * B.x) / 6); R.y += h * (T.y + (A.y + 2 * B.y) / 6); R.z += h * (T.z + (A.z + 2 * B.z) / 6);
            T.x += (A.x + 4 * B.x + C.x) / 6; T.y += (A.y + 4 * B.y + C.y) / 6; T.z += (A.z + 4 * B.z + C.z) / 6;
        } else {
            float3 D = compute_Dfn_nGradn(R, KP);
            R.x += T.x * h; R.y += T.y * h; R.z += T.z * h;
            T.x += D.x * h; T.y += D.y * h; T.z += D.z * h;
        }
        //Leaves when the integrator stepped outside the box
        if (R.x <= KP.BoxMin.x || R.x >= KP.BoxMax.x || R.y <= KP.BoxMin.y || R.y >= KP.BoxMax.y || R.z <= KP.BoxMin.z || R.z >= KP.BoxMax.z) break;
    }
    return acc;
}

__global__ void traceRays(float *renderedImg, KernelParams KP, CameraParameters CP) {
    int xPixel = KP.TileX0 + blockIdx.x * blockDim.x + threadIdx.x;
    int yPixel = KP.TileY0 + blockIdx.y * blockDim.y + threadIdx.y;
    if ((xPixel >= KP.TileX1) || (yPixel >= KP.TileY1)) { return; } //Idles if pixels beyond tile / camera sensor size

    //R18: one independent Philox random stream per pixel (R17 indexed 64 shared curandStates by threadIdx only,
    //so every block raced on the same states and the lens sampling repeated with an 8x8 pixel period).
    unsigned long long pixelId = (unsigned long long)yPixel * CP.ImageWidthPixels + xPixel;
    curandStatePhilox4_32_10_t rng;
    curand_init(KP.Seed, KP.RngSubsequenceOffset + pixelId, 0, &rng);

    double lensDiameter = CP.lensFocalLength / CP.lensFnumber;
    double IntensityIntegrator = 0.0;
    for (int ray = 0; ray < KP.RaysPerPixel; ray++) {
        //Randomly samples rays uniformly over the lens aperture
        double rLens = sqrt((double)curand_uniform(&rng)) * (lensDiameter / 2);
        double thetaLens = (double)curand_uniform(&rng) * 2 * PI;
        double3 o, d;
        generateRay(CP, xPixel, yPixel, cos(thetaLens) * rLens, sin(thetaLens) * rLens, o, d);

        double tNear, tFar;
        if (!intersectBox(o, d, KP.BoxMin, KP.BoxMax, tNear, tFar)) continue;
        if (KP.IntegratorMode == EmissionOnly) IntensityIntegrator += integrateStraight(o, d, tNear, tFar, KP);
        else IntensityIntegrator += integrateRefracting(o, d, tNear, KP);
    }

    //R18: average over rays, so intensity = mean line integral of emission [emission units * m], independent of
    //RaysTracedPerPixel (R17 summed the rays and then normalized each image to 0..255).
    renderedImg[pixelId] = (float)(IntensityIntegrator / KP.RaysPerPixel);
}

#pragma endregion

// ====================Host-side GPU helpers================
#pragma region
struct VolumeTexture {
    cudaArray_t array = nullptr;
    cudaTextureObject_t tex = 0;
};

VolumeTexture UploadVolume(const vector<float>& data, int3 dims, int filtering) {
    //R18: texture objects (texture references were deprecated in CUDA 11 and removed in CUDA 12).
    VolumeTexture V;
    cudaExtent extent = make_cudaExtent(dims.x, dims.y, dims.z);
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    CUDA_CHECK(cudaMalloc3DArray(&V.array, &desc, extent, cudaArrayDefault));
    cudaMemcpy3DParms copyParams = {0};
    copyParams.srcPtr = make_cudaPitchedPtr((void*)data.data(), dims.x * sizeof(float), dims.x, dims.y);
    copyParams.dstArray = V.array;
    copyParams.extent = extent;
    copyParams.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&copyParams));

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = V.array;
    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.filterMode = (filtering == FILTER_HARDWARE) ? cudaFilterModeLinear : cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 0; //texel coordinates (see sampleVolume)
    CUDA_CHECK(cudaCreateTextureObject(&V.tex, &resDesc, &texDesc, nullptr));
    return V;
}

void FreeVolume(VolumeTexture& V) {
    if (V.tex) CUDA_CHECK(cudaDestroyTextureObject(V.tex));
    if (V.array) CUDA_CHECK(cudaFreeArray(V.array));
    V = VolumeTexture();
}

string BuildOutputName(const RendererParameters& RP, int camera, int frame, float iorScale) {
    string s = RP.OutputFileName;
    char iorStr[32]; snprintf(iorStr, sizeof(iorStr), "%.4f", 1.0f + iorScale);
    replaceAllCaseInsensitive(s, "<Camera>", to_string(camera));
    replaceAllCaseInsensitive(s, "<Frame>", to_string(frame));
    bool hasIOR = replaceAllCaseInsensitive(s, "<IOR>", iorStr);
    if (!hasIOR && RP.IOR_Scale_List.size() > 1) s += string("_IOR_") + iorStr; //avoid overwriting files
    return s;
}

void WriteCameraGeometry(const string& fileName, const vector<CameraParameters>& cams, const RendererParameters& RP) {
    //R18: writes the exact camera geometry used for rendering, so the tomography code (RAYTRACE model) or
    //an independent reference can rebuild identical rays.
    ofstream f(fileName);
    f << setprecision(17);
    f << "#Glowbox camera geometry (CUDA_Raytracer_R18). Units: meters. World ray for a pixel through lens point (lx,ly):\n";
    f << "#  sensor point s=((px+0.5)/W-0.5)*sensorWidth, ((py+0.5)/H-0.5)*sensorHeight ; lens centre C = SensorPos - R*[0,0,lensZ]\n";
    f << "#  R columns: camera x, camera y, unit vector target->sensor. Image (px,py) = (column,row), row 0 is the first row of the image file.\n";
    f << "#Box size " << RP.BoxSize.x << " " << RP.BoxSize.y << " " << RP.BoxSize.z << " centre " << RP.BoxOrigin.x << " " << RP.BoxOrigin.y << " " << RP.BoxOrigin.z << "\n";
    for (size_t c = 0; c < cams.size(); c++) {
        const CameraParameters& C = cams[c];
        double lensC[3];
        for (int i = 0; i < 3; i++) lensC[i] = -(C.cameraRotationMatrix[i][2] * C.lensZlocation) + (i == 0 ? C.cameraSensorPosition.x : i == 1 ? C.cameraSensorPosition.y : C.cameraSensorPosition.z);
        double focusDist = 1.0 / (1.0 / C.lensFocalLength - 1.0 / C.lensZlocation);
        f << "Camera " << c << "\n";
        f << "  ImageWidthPixels " << C.ImageWidthPixels << "\n  ImageHeightPixels " << C.ImageHeightPixels << "\n";
        f << "  sensorWidth " << C.sensorWidth << "\n  sensorHeight " << C.sensorHeight << "\n";
        f << "  lensFnumber " << C.lensFnumber << "\n  lensZlocation " << C.lensZlocation << "\n  lensFocalLength " << C.lensFocalLength << "\n";
        f << "  cameraTarget " << C.cameraTarget.x << " " << C.cameraTarget.y << " " << C.cameraTarget.z << "\n";
        f << "  cameraSensorPosition " << C.cameraSensorPosition.x << " " << C.cameraSensorPosition.y << " " << C.cameraSensorPosition.z << "\n";
        for (int i = 0; i < 3; i++) f << "  R" << i << " " << C.cameraRotationMatrix[i][0] << " " << C.cameraRotationMatrix[i][1] << " " << C.cameraRotationMatrix[i][2] << "\n";
        f << "  lensCentre " << lensC[0] << " " << lensC[1] << " " << lensC[2] << "\n";
        f << "  focusDistanceFromLens " << focusDist << "\n";
        f << "  pinholeFocalLengthPixels " << C.lensZlocation / (C.sensorWidth / C.ImageWidthPixels) << " " << C.lensZlocation / (C.sensorHeight / C.ImageHeightPixels) << "\n";
    }
}
#pragma endregion

// ======================================================================================
// ==================================Main Function=======================================
// ======================================================================================

int main(int argc, char** argv) {
    vector<CameraParameters> CameraConfigVector;
    RendererParameters RenderConfig;

    //Reads input file to configure cameras
    printf("==============Reading Input Parameter File...==============\n");
    string fileName = (argc > 1) ? argv[1] : "Arguments.conf"; //R18: config file can be passed on the command line
    if (!ParseInputParameterFile(fileName, CameraConfigVector, RenderConfig)){
        printf("Error reading input file! Aborting.\n");
        return EXIT_FAILURE;
    }
    for (CameraParameters& C : CameraConfigVector) InitializeCameraRotationMatrix(C);

    bool needIOR = any_of(RenderConfig.IOR_Scale_List.begin(), RenderConfig.IOR_Scale_List.end(), [](float v) { return v != 0.0f; });

    //Figures out how many VTK files to render by looking into the filename convention
    vector<pair<int, string>> BoxDataFiles; //(frame number, path)
    path pathObj(RenderConfig.BoxDataFile);
    string BoxPath = pathObj.parent_path().string();
    if (BoxPath.empty()) BoxPath = "."; //R18: directory_iterator("") throws for a bare file name
    string BoxFileName = pathObj.filename().string();
    size_t pos = toLower(BoxFileName).find("<frame>"); //R18: case-insensitive (the tomography code uses <Frame>)
    if (pos == std::string::npos) {
        printf("No pattern <frame> found, so using the full file name below as the VTK file:\n %s\n", RenderConfig.BoxDataFile.c_str());
        BoxDataFiles.push_back({0, RenderConfig.BoxDataFile});
    } else {
        //R18: the literal parts are regex-escaped and the frame number is captured by the regex group
        //(R17 built the pattern by string replacement, which broke for names containing regex characters).
        string BeforeFrame = BoxFileName.substr(0, pos);
        string AfterFrame = BoxFileName.substr(pos + 7);
        regex regex_pattern(escapeRegex(BeforeFrame) + "(\\d+)" + escapeRegex(AfterFrame), regex::icase);
        printf("Searching directory %s for files of the pattern %s...\n", BoxPath.c_str(), BoxFileName.c_str());
        for (const auto& entry : directory_iterator(BoxPath)) {
            string ThisFileName = entry.path().filename().string();
            smatch m;
            if (is_regular_file(entry) && regex_match(ThisFileName, m, regex_pattern)) {
                int number = stoi(m[1].str());
                printf("-- File %s matches. Frame number = %d.\n", ThisFileName.c_str(), number);
                BoxDataFiles.push_back({number, entry.path().string()});
            }
        }
        sort(BoxDataFiles.begin(), BoxDataFiles.end()); //R18: deterministic frame order
        if (BoxDataFiles.empty()) { printf("No files match the pattern. Aborting.\n"); return EXIT_FAILURE; }
    }

    //Output directory (from the output pattern) is created if needed
    path outDir = path(RenderConfig.OutputFileName).parent_path();
    if (!outDir.empty()) create_directories(outDir);
    bool geometryWritten = false;

    //Now let's go through all VTK boxes and render each of them!
    for (const auto& frameEntry : BoxDataFiles) {
        int ThisFileNumber = frameEntry.first;
        const string& ThisBoxFile = frameEntry.second;
        clock_t tRead = clock();

        BoxContents VTK_Contents;
        printf("==============Reading Box Data File '%s'...==============\n", ThisBoxFile.c_str());
        if (!ReadVTK(ThisBoxFile, VTK_Contents, needIOR)){
            printf("Error reading box data file! Aborting.\n");
            return EXIT_FAILURE;
        }
        printf("File Reading Time: %f s\n", ((double)(clock() - tRead)) / CLOCKS_PER_SEC);

        RendererParameters RP = RenderConfig; //per-frame copy (geometry may come from this file)
        ResolveBoxGeometry(RP, VTK_Contents);

        //Voxel spacing and integration step (half a voxel, as in R17)
        RP.GridDelta.x = RP.BoxSize.x / VTK_Contents.BoxGridSize.x;
        RP.GridDelta.y = RP.BoxSize.y / VTK_Contents.BoxGridSize.y;
        RP.GridDelta.z = RP.BoxSize.z / VTK_Contents.BoxGridSize.z;
        RP.StepSize = min(min(RP.GridDelta.x, RP.GridDelta.y), RP.GridDelta.z) / 2;

        if (!geometryWritten) {
            string geomFile = (outDir / "Render_CameraGeometry.txt").string();
            WriteCameraGeometry(geomFile, CameraConfigVector, RP);
            printf("Camera geometry written to %s\n", geomFile.c_str());
            geometryWritten = true;
        }

        //Loads the 3D textures to GPU memory (R18: the IOR volume is only uploaded when it is used)
        VolumeTexture emissionVol = UploadVolume(VTK_Contents.Emission_Field, VTK_Contents.BoxGridSize, RP.TextureFiltering);
        VolumeTexture iorVol;
        if (needIOR) iorVol = UploadVolume(VTK_Contents.IOR_Field, VTK_Contents.BoxGridSize, RP.TextureFiltering);
        VTK_Contents.Emission_Field.clear(); VTK_Contents.Emission_Field.shrink_to_fit();
        VTK_Contents.IOR_Field.clear(); VTK_Contents.IOR_Field.shrink_to_fit();

        KernelParams KP;
        KP.BoxMin = {RP.BoxOrigin.x - RP.BoxSize.x / 2, RP.BoxOrigin.y - RP.BoxSize.y / 2, RP.BoxOrigin.z - RP.BoxSize.z / 2};
        KP.BoxMax = {RP.BoxOrigin.x + RP.BoxSize.x / 2, RP.BoxOrigin.y + RP.BoxSize.y / 2, RP.BoxOrigin.z + RP.BoxSize.z / 2};
        KP.GridSize = VTK_Contents.BoxGridSize;
        KP.GridDelta = RP.GridDelta;
        KP.StepSize = RP.StepSize;
        KP.RaysPerPixel = RP.RaysTracedPerPixel;
        KP.Filtering = RP.TextureFiltering;
        KP.Seed = RP.RandomSeed + 1000003ULL * (unsigned long long)ThisFileNumber; //different noise per frame, reproducible
        KP.EmissionTex = emissionVol.tex;
        KP.IORTex = iorVol.tex;

        //Renders every camera/IOR combination, keeping the float images for a common preview scale
        struct RenderedImage { string name; int W, H; vector<float> pixels; float maxVal; };
        vector<RenderedImage> images;

        printf("Total Number of Cameras: %zu\n", CameraConfigVector.size());
        for (size_t currentCamera = 0; currentCamera < CameraConfigVector.size(); currentCamera++) {
            const CameraParameters& CameraConfig = CameraConfigVector[currentCamera];
            for (size_t IORidx = 0; IORidx < RP.IOR_Scale_List.size(); IORidx++) {
                KP.IOR_Scale = RP.IOR_Scale_List[IORidx];
                KP.IntegratorMode = (KP.IOR_Scale == 0) ? EmissionOnly : RP.RefractionIntegrator;
                KP.RngSubsequenceOffset = ((unsigned long long)(currentCamera * RP.IOR_Scale_List.size() + IORidx)) << 32;
                printf("=============Rendering Camera %zu, IOR %.4f =============\n", currentCamera, 1 + KP.IOR_Scale);

                int W = CameraConfig.ImageWidthPixels, H = CameraConfig.ImageHeightPixels;
                size_t nPix = (size_t)W * H;
                float* d_renderedImg;
                CUDA_CHECK(cudaMalloc(&d_renderedImg, nPix * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_renderedImg, 0, nPix * sizeof(float)));

                cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
                CUDA_CHECK(cudaEventRecord(e0));
                //R18: tiled launches; each kernel is short enough not to trigger the Windows display watchdog (TDR)
                dim3 threadsPerBlock(RP.NumberOfThreadsPerSide, RP.NumberOfThreadsPerSide);
                for (int ty = 0; ty < H; ty += RP.TileSize) {
                    for (int tx = 0; tx < W; tx += RP.TileSize) {
                        KP.TileX0 = tx; KP.TileY0 = ty; KP.TileX1 = min(tx + RP.TileSize, W); KP.TileY1 = min(ty + RP.TileSize, H);
                        dim3 numBlocks((KP.TileX1 - tx + threadsPerBlock.x - 1) / threadsPerBlock.x, (KP.TileY1 - ty + threadsPerBlock.y - 1) / threadsPerBlock.y);
                        traceRays<<<numBlocks, threadsPerBlock>>>(d_renderedImg, KP, CameraConfig);
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaDeviceSynchronize());
                    }
                }
                CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
                float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));

                RenderedImage img; img.W = W; img.H = H; img.pixels.resize(nPix);
                CUDA_CHECK(cudaMemcpy(img.pixels.data(), d_renderedImg, nPix * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaFree(d_renderedImg));
                img.maxVal = *max_element(img.pixels.begin(), img.pixels.end());
                img.name = BuildOutputName(RP, (int)currentCamera, ThisFileNumber, KP.IOR_Scale);
                printf("Raytracer - GPU time: %.1f ms; max intensity %g\n", ms, img.maxVal);
                images.push_back(move(img));
            }
        }

        //Saves the images. Float PFM keeps absolute intensities; BMP previews share one scale per frame.
        float frameMax = 0; for (const auto& im : images) frameMax = max(frameMax, im.maxVal);
        double previewScale = (RP.PreviewScale > 0) ? RP.PreviewScale : (frameMax > 0 ? frameMax : 1.0);
        path summaryPath = path(BuildOutputName(RP, 0, ThisFileNumber, 0)).parent_path() / ("Render_F" + to_string(ThisFileNumber) + "_Summary.txt");
        ofstream summary(summaryPath);
        summary << setprecision(9) << "#Frame " << ThisFileNumber << " from " << ThisBoxFile << "\n";
        summary << "#Pixel values in the PFM files are the mean emission line integral (emission units x meters).\n";
        summary << "PreviewScale " << previewScale << "   #BMP value = round(255 * I / PreviewScale), clipped to 0..255\n";
        for (const auto& im : images) {
            if (RP.SaveFloatImages) {
                CImg<float> c_img(im.W, im.H);
                cimg_forXY(c_img, x, y) { c_img(x, y) = im.pixels[(size_t)y * im.W + x]; }
                c_img.save_pfm((im.name + ".pfm").c_str());
            }
            if (RP.SavePreviewBMP) {
                CImg<unsigned char> c_img(im.W, im.H);
                cimg_forXY(c_img, x, y) {
                    double v = 255.0 * im.pixels[(size_t)y * im.W + x] / previewScale;
                    c_img(x, y) = (unsigned char)min(255.0, max(0.0, floor(v + 0.5)));
                }
                c_img.save_bmp((im.name + ".bmp").c_str());
            }
            summary << im.name << " max " << im.maxVal << "\n";
            printf("Saved %s (.pfm/.bmp)\n", im.name.c_str());
        }

        printf("====================================================\n");
        //Frees memory (R18: the texture arrays themselves are freed; R17 overwrote their handles and leaked them)
        FreeVolume(emissionVol); FreeVolume(iorVol);
        size_t freeMem, totalMem; CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
        printf("GPU memory free after frame %d: %.1f MB of %.1f MB\n", ThisFileNumber, freeMem / 1048576.0, totalMem / 1048576.0);
    }
    printf("Done!\n");
    return 0;
}
