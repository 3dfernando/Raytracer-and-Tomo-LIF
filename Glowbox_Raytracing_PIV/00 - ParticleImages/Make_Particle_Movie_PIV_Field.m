clear; clc; close all;

%Loads the velocity field
disp('Loading V...')
H5File='Y:\EXPERIMENT-FISHTANK\03 - Tomography Algorithm Development\30 - Reference Boxes\03 - Mixing Turbulence - Actual PIV\HDF5_VTK\mixing512_Velocity.h5';
V=h5read(H5File,'/Velocity_1000');

%% Starts here
BoxSize = 0.1;
ParticleCount = 20000;
nFrames=10;
particleCoords = (rand(3,ParticleCount) - 0.5)*BoxSize;

% [xp,yp]=meshgrid(linspace(-0.5*BoxSize,0.5*BoxSize,100),linspace(-0.5*BoxSize,0.5*BoxSize,100));
% zp=0*xp;
% particleCoords(1,:)=xp(:);
% particleCoords(2,:)=yp(:);
% particleCoords(3,:)=zp(:);

x=linspace(-BoxSize/2,BoxSize/2,size(V,2));
y=linspace(-BoxSize/2,BoxSize/2,size(V,3));
z=linspace(-BoxSize/2,BoxSize/2,size(V,4));

[X, Y, Z]=meshgrid(x,y,z);

dt=0.002;

%% Saves particle trajectories
for i=1:nFrames
    u=interp3(X,Y,Z,squeeze(V(1,:,:,:)),particleCoords(1,:),particleCoords(2,:),particleCoords(3,:));
    v=interp3(X,Y,Z,squeeze(V(2,:,:,:)),particleCoords(1,:),particleCoords(2,:),particleCoords(3,:));
    w=interp3(X,Y,Z,squeeze(V(3,:,:,:)),particleCoords(1,:),particleCoords(2,:),particleCoords(3,:));

    xNew=particleCoords(1,:)+u.*dt;
    yNew=particleCoords(2,:)+v.*dt;
    zNew=particleCoords(3,:)+w.*dt;

    %Wraps around
    xNew(xNew>(BoxSize/2)) = xNew(xNew>(BoxSize/2))-BoxSize;
    yNew(yNew>(BoxSize/2)) = yNew(yNew>(BoxSize/2))-BoxSize;
    zNew(zNew>(BoxSize/2)) = zNew(zNew>(BoxSize/2))-BoxSize;

    xNew(xNew<(-BoxSize/2)) = xNew(xNew<(-BoxSize/2))+BoxSize;
    yNew(yNew<(-BoxSize/2)) = yNew(yNew<(-BoxSize/2))+BoxSize;
    zNew(zNew<(-BoxSize/2)) = zNew(zNew<(-BoxSize/2))+BoxSize;

    %Updates particles
    particleCoords(1,:)=xNew;
    particleCoords(2,:)=yNew;
    particleCoords(3,:)=zNew;

    dataStructure(1).name = 'PIV';
    dataStructure(1).data = particleCoords;
    
    VTKfile=['PIV_' num2str(ParticleCount) '_Movie_' num2str(i,'%04d') '.vtk'];
    vtkwrite(VTKfile,'field', 'PARTICLES', dataStructure, 'BINARY');
    
    plot3(particleCoords(1,:), particleCoords(2,:), particleCoords(3,:), 'b.');
    daspect([1 1 1])
    drawnow;pause(0.005);
    disp(['#' num2str(i)]);
end

