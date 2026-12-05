clear; clc; close all;

%Particles sit centered at origin
BoxSize = 0.1;
ParticleX=linspace(-0.04, 0.04, 9);
ParticleY=linspace(-0.04, 0.04, 9);
ParticleZ=linspace(0, 0, 1);

[PX,PY,PZ]=ndgrid(ParticleX, ParticleY, ParticleZ);

particleCoords = [PX(:) PY(:) PZ(:)]';

dataStructure(1).name = 'PIV';
dataStructure(1).data = particleCoords;

vtkwrite('ParticleGrid.vtk','field', 'PARTICLES', dataStructure, 'BINARY')

plot3(particleCoords(1,:), particleCoords(2,:), particleCoords(3,:), 'b.');
daspect([1 1 1])

