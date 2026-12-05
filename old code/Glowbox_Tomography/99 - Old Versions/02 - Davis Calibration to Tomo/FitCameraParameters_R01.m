function [LensZlocation,cameraTarget, cameraSensorPosition] = FitCameraParameters_R01(PointsCamera, PointsWorld, SensorSize_px, SensorSize_m, nAttempts)
    %This function fits a camera (parameters are LensZlocation, cameraTarget and cameraSensorPosition)
    %given the Nx2 array PointsCamera (positions of the calibration dot centers in pixel space)
    %and the actual calibration dot positions in physical space (in meters, Nx3)
    %SensorSize_px = [width height] in px
    %SensorSize_m = [width height] in m

    minErr=1e10;

    for i=1:nAttempts %Tries optimizing multiple times to eliminate arriving at the wrong local optimum
        lensZ0=rand()*0.2;        

        Rx0=rand()*2*pi; Ry0=rand()*2*pi; Rz0=rand()*2*pi; 
        R0=eul2rotm([Rx0; Ry0; Rz0]);
        sensorPos0=R0*[1;0;0];

    
        x0=[lensZ0;Rx0;Ry0;Rz0;sensorPos0];
        
        %Converts from coords in pixel space to coordinates in meters in the sensor
        PointsSensor(:,1)=SensorSize_m(1) * (PointsCamera(:,1)/SensorSize_px(1) - 0.5);
        PointsSensor(:,2)=SensorSize_m(2) * (PointsCamera(:,2)/SensorSize_px(2) - 0.5);

        Ferr=@(x) FitError(x, PointsSensor, PointsWorld);
    
        opts=optimoptions('fmincon','Algorithm','active-set');
        x = fmincon(Ferr,x0,[],[],[],[],[0.005;-pi;-pi;-pi;-1e3;-1e3;-1e3],[0.5;pi;pi;pi;1e3;1e3;1e3],[],opts);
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

function ProjError=FitError(x, PointsCamera, PointsWorld)
    %Outputs the calibration error
    LensZlocation=x(1);
    Rx=x(2);
    Ry=x(3);
    Rz=x(4);
    T=x(5:7);
    R=eul2rotm([Rx; Ry; Rz]);
    
    %Perform the transformation from world to camera coordinates
    PointsCamera_proj=zeros(size(PointsWorld,1),2);
    for i=1:size(PointsWorld,1)
        W=PointsWorld(i,:)';
        TminusW=T-W;
        CoordsCamera=R'*TminusW; %In physical space
        Phi1=(0 - CoordsCamera(1))/(CoordsCamera(3) - LensZlocation);
        Theta1=(0 - CoordsCamera(2))/(CoordsCamera(3) - LensZlocation); %pinhole model (lens diameter = 0)
        PointsCamera_proj(i,1) = Phi1 * LensZlocation;
        PointsCamera_proj(i,2) = Theta1 * LensZlocation;
    end

    %ProjError=sum(sqrt((PointsCamera(:,1)-PointsCamera_proj(:,1)).^2 + (PointsCamera(:,2)-PointsCamera_proj(:,2)).^2));
    ProjError=sum((PointsCamera(:)*1e3-PointsCamera_proj(:)*1e3).^2);

    cla
    plot(PointsCamera(:,1),PointsCamera(:,2),'k.'); hold on; daspect([1 1 1])
    plot(PointsCamera_proj(:,1),PointsCamera_proj(:,2),'b.');
    drawnow;
end



