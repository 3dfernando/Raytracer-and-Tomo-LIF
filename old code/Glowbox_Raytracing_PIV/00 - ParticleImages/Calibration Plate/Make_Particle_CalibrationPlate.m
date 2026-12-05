clear; clc; close all;


%Makes a calibration grid with random points
disp('Making Calibration Grid...')
dotR = 0.002; dotStart = -0.04; dotEnd = 0.04; dotSpacing = 0.008;
particlesPerDot = 5e4;
dotGridMatrix = dotStart:dotSpacing:dotEnd;

particleCoords=zeros(3,(length(dotGridMatrix)^2) * particlesPerDot);
removeParticles=zeros(1,(length(dotGridMatrix)^2) * particlesPerDot);
i=1;

for calX=dotGridMatrix
    for calY=dotGridMatrix
        for p=1:particlesPerDot
            if ((calX == dotEnd) && (calY == dotEnd))
                %Makes a triangle
                r=sqrt(rand())*dotR;
                theta=rand()*2*pi;
    
                x=r*cos(theta);
                y=r*sin(theta);

                r=max(max(x+y*sqrt(3),x-y*sqrt(3)),-2*x);
                if r<dotR
                    particleCoords(:,i)=[x+calX y+calY 0];
                else
                    particleCoords(:,i)=[calX calY 0];
                    removeParticles(i)=1;
                end
            else
                %Makes a circle
                r=sqrt(rand())*dotR;
                theta=rand()*2*pi;
    
                x=r*cos(theta)+calX;
                y=r*sin(theta)+calY;
                particleCoords(:,i)=[x y 0];
            end
            i=i+1;
        end        
    end
end
particleCoords(:,removeParticles==1)=[]; %removes the particles in the triangle

plot3(particleCoords(1,:),particleCoords(2,:),particleCoords(3,:),'k.')


%% Saves particles

dataStructure(1).name = 'PIV';
dataStructure(1).data = particleCoords;

disp('Saving vtk...')
VTKfile='CalibrationPlate.vtk';
vtkwrite(VTKfile,'field', 'PARTICLES', dataStructure, 'BINARY');
    

