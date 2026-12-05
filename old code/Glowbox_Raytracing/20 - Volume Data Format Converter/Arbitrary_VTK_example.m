%For file construction and debug purposes
clear; clc; close all;

x=1:3;y=1:4;z=1:5;
E=zeros(length(x),length(y),length(z));

for xx=1:length(x)
    for yy=1:length(y)
        for zz=1:length(z)
            E(xx,yy,zz)=(zz-1)*length(x)*length(y)+(yy-1)*length(x)+(xx-1);
        end
    end
end


vtkwrite('Example.vtk','RECTILINEAR_GRID',x,y,z, 'Binary', ...
    'scalars','EMISSION',E, 'scalars','IOR',E);






