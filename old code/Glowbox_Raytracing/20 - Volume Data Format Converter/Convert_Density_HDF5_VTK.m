clear; clc; close all;

%% Loads file
fName = 'mixing512.h5';
DensityField=h5read(fName,'/Density_1000');
x=h5read(fName,'/xcoor');
y=h5read(fName,'/ycoor');
z=h5read(fName,'/zcoor');

DensityField=squeeze(DensityField);

%% Manipulates density field to generate IOR and Emission fields.

EmissionField=(DensityField-min(DensityField(:)))/(max(DensityField(:))-min(DensityField(:)));
EmissionFieldOut=EmissionField.^6;

iorFieldScaleFactor=1e-1;%7.8e-4; %SF6 IOR=1.000783 [https://wap.guidechem.com/trade/sulfur-hexafluoride-sf6--id3758153.html]
iorField=(DensityField-mean(DensityField(:)));
iorField=iorFieldScaleFactor*iorField/(max(abs(iorField(:))));
iorField=1+iorField;

%iorField=ones(size(iorField)); %In case we don't want to simulate refraction. Comment it out if needed


vtkwrite('mixing512_TurbulenceJHU_IOR_1.100.vtk','RECTILINEAR_GRID',x,y,z, 'Binary', ...
    'scalars','EMISSION',EmissionFieldOut, 'scalars','IOR',iorField);




