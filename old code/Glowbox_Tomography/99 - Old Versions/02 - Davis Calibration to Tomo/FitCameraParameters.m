function [LensZlocation,cameraTarget, cameraSensorPosition] = FitCameraParameters(PointsCamera, PointsWorld, SensorSize_px, SensorSize_m, nAttempts)
    %This function fits a camera (parameters are LensZlocation, cameraTarget and cameraSensorPosition)
    %given the Nx2 array PointsCamera (positions of the calibration dot centers in pixel space)
    %and the actual calibration dot positions in physical space (in meters, Nx3)
    %SensorSize_px = [width height] in px
    %SensorSize_m = [width height] in m

    minErr=1e10;

    for i=1:nAttempts %Tries optimizing multiple times to eliminate arriving at the wrong local optimum
        lensZ0=rand()*0.2;
        target0=[0; 0; 0];

        Rx0=rand()*2*pi; Ry0=rand()*2*pi; Rz0=rand()*2*pi; 
        R=eul2rotm([Rx0; Ry0; Rz0]);
        sensorPos0=R*[1;0;0];
        %sensorPos0=[-0.9905; 0.7196; 0.5];
    
        x0=[lensZ0;target0;sensorPos0];
        Ferr=@(x) FitError(x, PointsCamera, PointsWorld, SensorSize_px, SensorSize_m);
    
        opts=optimoptions('fmincon','Algorithm','interior-point');
        x = fmincon(Ferr,x0,[],[],[],[],[0.005/1e3;-1;-1;-1;-1;-1;-1]*1e3,[0.5/1e3;1;1;1;1;1;1]*1e3,[],opts);
        thisErr=Ferr(x);
        if thisErr<minErr
            minErr=thisErr;
            xBest=x;
        end
    end

    Ferr(xBest);

    LensZlocation=xBest(1);
    cameraTarget=xBest(2:4);
    cameraSensorPosition=xBest(5:7);
end

function ProjError=FitError(x, PointsCamera, PointsWorld, SensorSize_px, SensorSize_m)
    %Outputs the calibration error
    LensZlocation=x(1);
    cameraTarget=x(2:4);
    cameraSensorPosition=x(5:7);
    PointsCameraProjected=WorldToCamera(PointsWorld, SensorSize_px, SensorSize_m, LensZlocation,cameraTarget, cameraSensorPosition);
    ProjError=sum(sqrt((PointsCamera(:,1)-PointsCameraProjected(:,1)).^2 + (PointsCamera(:,2)-PointsCameraProjected(:,2)).^2));
    %ProjError=sum(abs(PointsCamera(:)-PointsCameraProjected(:)));

    % cla
    % plot(PointsCamera(:,1),PointsCamera(:,2),'k.'); hold on; daspect([1 1 1])
    % plot(PointsCameraProjected(:,1),PointsCameraProjected(:,2),'b.');
    % drawnow;
end



