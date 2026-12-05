clear; clc; close all;

%This generates a .conf file for the cameras and renderer according to some
%automated rule.

%% =====1. Camera definition=======
%All cameras
pixel=10e-6; %size of the pixel
ImageWidthPixels = 1600; ImageHeightPixels = 1000;
sensorWidth = ImageWidthPixels * pixel; sensorHeight = ImageHeightPixels * pixel;
lensFnumber = 22; lensZlocation = 0.115; lensFocalLength = 0.105;
cameraTarget = [0 0 0];

%Calculates required distance to focus
objectDistance = (lensFocalLength*lensZlocation)/(lensZlocation-lensFocalLength);
sensorDistance = objectDistance + lensZlocation; %this is the distance used to locate the sensor

%Makes a ring of cameras at the top
yHeight = 0.25;
Cameras = struct;
i=1;
alpha=pi/6;
for theta = linspace(alpha, pi-alpha, 4)
    Cameras(i).ImageWidthPixels = ImageWidthPixels;
    Cameras(i).ImageHeightPixels = ImageHeightPixels;
    Cameras(i).sensorWidth = sensorWidth;
    Cameras(i).sensorHeight = sensorHeight;
    Cameras(i).lensFnumber = lensFnumber;
    Cameras(i).lensZlocation = lensZlocation;
    Cameras(i).lensFocalLength = lensFocalLength;
    Cameras(i).cameraTarget = cameraTarget;

    r = sqrt(sensorDistance^2 - yHeight^2);
    Cameras(i).cameraSensorPosition = [r*cos(theta), yHeight, r*sin(theta)];
    plot3(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), 'b*'); hold on; daspect([1 1 1])
    plot3([Cameras(i).cameraSensorPosition(1) Cameras(i).cameraTarget(1)], [Cameras(i).cameraSensorPosition(2) Cameras(i).cameraTarget(2)], [Cameras(i).cameraSensorPosition(3) Cameras(i).cameraTarget(3)], 'b-'); 
    text(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), num2str(i));
    i = i+1;
end

%Makes a ring of cameras at the bottom
yHeight = -0.7;
for theta = linspace(alpha, pi-alpha, 4)
    Cameras(i).ImageWidthPixels = ImageWidthPixels;
    Cameras(i).ImageHeightPixels = ImageHeightPixels;
    Cameras(i).sensorWidth = sensorWidth;
    Cameras(i).sensorHeight = sensorHeight;
    Cameras(i).lensFnumber = lensFnumber;
    Cameras(i).lensZlocation = lensZlocation;
    Cameras(i).lensFocalLength = lensFocalLength;
    Cameras(i).cameraTarget = cameraTarget;

    r = sqrt(sensorDistance^2 - yHeight^2);
    Cameras(i).cameraSensorPosition = [r*cos(theta), yHeight, r*sin(theta)];
    plot3(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), 'k*'); hold on; daspect([1 1 1])
    plot3([Cameras(i).cameraSensorPosition(1) Cameras(i).cameraTarget(1)], [Cameras(i).cameraSensorPosition(2) Cameras(i).cameraTarget(2)], [Cameras(i).cameraSensorPosition(3) Cameras(i).cameraTarget(3)], 'k-'); 
    text(Cameras(i).cameraSensorPosition(1), Cameras(i).cameraSensorPosition(2), Cameras(i).cameraSensorPosition(3), num2str(i));
    i = i+1;
end

B=0.05;
plot3([-B B B -B -B], [-B -B B B -B], [0 0 0 0 0], 'r-','linewidth',2);


%% =====2. File output=======

%Prepares contents in memory
FileContents = {['Glowbox_CameraCount ' num2str(length(Cameras))], 'RP_NumberOfThreadsPerSide 8', 'RP_RaysTracedPerPixel 100', ''};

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

stop;
writelines(FileContents,"Arguments.conf");
