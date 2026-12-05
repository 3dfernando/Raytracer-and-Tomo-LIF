clear; clc; close all;

%This generates a .conf file for the cameras and renderer according to some
%automated rule.

%% =====1. Camera definition=======
%All cameras
ImageWidthPixels = 512; ImageHeightPixels = 512;
sensorWidth = 0.016; sensorHeight = 0.016;
lensFnumber = 100; lensZlocation = 0.115; lensFocalLength = 0.105;
cameraTarget = [0 0 0];

%Calculates required distance to focus
objectDistance = (lensFocalLength*lensZlocation)/(lensZlocation-lensFocalLength);
sensorDistance = objectDistance + lensZlocation; %this is the distance used to locate the sensor

%Makes a ring of cameras at the top
zHeight = 0.5;
Cameras = struct;
n1= 4; n2 = 7;
phi2 = 10; phi1 = phi2/2; %<<<<< Aperture
phi = [0 ones(1,n1) * phi1 ones(1,n2) * phi2];
theta = [0 linspace(180/n1,360-180/n1,n1) linspace(0,360*(n2-1)/n2,n2)];

for i = 1:length(phi)
    Cameras(i).ImageWidthPixels = ImageWidthPixels;
    Cameras(i).ImageHeightPixels = ImageHeightPixels;
    Cameras(i).sensorWidth = sensorWidth;
    Cameras(i).sensorHeight = sensorHeight;
    Cameras(i).lensFnumber = lensFnumber;
    Cameras(i).lensZlocation = lensZlocation;
    Cameras(i).lensFocalLength = lensFocalLength;
    Cameras(i).cameraTarget = cameraTarget;

    r = sensorDistance;
    Cameras(i).cameraSensorPosition = [-r*cosd(phi(i)), r*sind(phi(i))*sind(theta(i)), r*sind(phi(i))*cosd(theta(i))];
    plot3(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), 'b*'); hold on; daspect([1 1 1])
    plot3([Cameras(i).cameraSensorPosition(1) Cameras(i).cameraTarget(1)], [Cameras(i).cameraSensorPosition(2) Cameras(i).cameraTarget(2)], [Cameras(i).cameraSensorPosition(3) Cameras(i).cameraTarget(3)], 'b-'); 
    text(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), num2str(i));
end

set(gcf,'color','w')


%% =====2. File output=======

%Prepares contents in memory
FileContents = {['Glowbox_CameraCount ' num2str(length(Cameras))], 'RP_NumberOfThreadsPerSide 8', 'RP_RaysTracedPerPixel 1', ...
    'RP_BoxSize 0.1', 'RP_GammaRelaxation 0.1', 'RP_ReconstructionIterations 10', 'RP_BoxDataFile mixing.vtk', ...
    'RP_TomographyAlgorithm MART', ''};

for i=1:length(Cameras)
    FileContents{end+1} = ['CP_ImageWidthPixels ' num2str(i-1) ' ' num2str(Cameras(i).ImageWidthPixels, '%0.0f')];
    FileContents{end+1} = ['CP_ImageHeightPixels ' num2str(i-1) ' ' num2str(Cameras(i).ImageHeightPixels, '%0.0f')];
    FileContents{end+1} = ['CP_sensorWidth ' num2str(i-1) ' ' num2str(Cameras(i).sensorWidth, '%0.4f')];
    FileContents{end+1} = ['CP_sensorHeight ' num2str(i-1) ' ' num2str(Cameras(i).sensorHeight, '%0.4f')];
    FileContents{end+1} = ['CP_lensFnumber ' num2str(i-1) ' ' num2str(Cameras(i).lensFnumber, '%0.4f')];
    FileContents{end+1} = ['CP_lensZlocation ' num2str(i-1) ' ' num2str(Cameras(i).lensZlocation, '%0.4f')];
    FileContents{end+1} = ['CP_lensFocalLength ' num2str(i-1) ' ' num2str(Cameras(i).lensFocalLength, '%0.4f')];
    FileContents{end+1} = ['CP_cameraTarget ' num2str(i-1) ' ' num2str(Cameras(i).cameraTarget(1), '%0.4f') ' ' num2str(Cameras(i).cameraTarget(2), '%0.4f') ' ' num2str(Cameras(i).cameraTarget(3), '%0.4f')];
    FileContents{end+1} = ['CP_cameraSensorPosition ' num2str(i-1) ' ' num2str(Cameras(i).cameraSensorPosition(1), '%0.4f') ' ' num2str(Cameras(i).cameraSensorPosition(2), '%0.4f') ' ' num2str(Cameras(i).cameraSensorPosition(3), '%0.4f')];
    FileContents{end+1} = '';
end

%stop;
writelines(FileContents,"Arguments.conf");
