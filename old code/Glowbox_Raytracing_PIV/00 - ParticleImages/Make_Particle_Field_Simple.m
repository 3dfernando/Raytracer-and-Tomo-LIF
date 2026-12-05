clear; clc; close all;

%Particles sit centered at origin
BoxSize = 0.1;
ParticleCount = 10;

particleCoords = (rand(3,ParticleCount) - 0.5)*BoxSize;

dataStructure(1).name = 'PIV';
dataStructure(1).data = particleCoords;

vtkwrite('Particles10.vtk','field', 'PARTICLES', dataStructure, 'BINARY')

plot3(particleCoords(1,:), particleCoords(2,:), particleCoords(3,:), 'b.');
daspect([1 1 1])

