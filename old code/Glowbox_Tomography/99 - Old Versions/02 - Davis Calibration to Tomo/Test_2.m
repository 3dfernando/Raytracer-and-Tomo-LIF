clear; clc; close all;

MarkXML=xml2struct('MarkPositionTable.xml');
ViewZ=[-20 -20 -20.8 -20.8]; %Z value of the plane to examine
z0=-20; %Z value of origin

%Gets marks from XML struct
Cameras=MarkXML.MarkTable.Camera;
for cam=1:length(Cameras)
    Views=Cameras{cam}.View;
    for view=1:length(Views)
        zView=str2double(Views{view}.Mark{1}.WorldPos.Attributes.z);
        if abs(zView-ViewZ(cam))<0.1
            %Close enough to the desired z
            Marks=Views{view}.Mark;
            xyCamera(cam).Value=zeros(length(Marks),2);
            xyzWorld(cam).Value=zeros(length(Marks),3);
            for m=1:length(Marks)
                xyCamera(cam).Value(m,1)=str2double(Marks{m}.RawPos.Attributes.x);
                xyCamera(cam).Value(m,2)=str2double(Marks{m}.RawPos.Attributes.y);

                xyzWorld(cam).Value(m,1)=str2double(Marks{m}.WorldPos.Attributes.x);
                xyzWorld(cam).Value(m,2)=str2double(Marks{m}.WorldPos.Attributes.y);
                xyzWorld(cam).Value(m,3)=str2double(Marks{m}.WorldPos.Attributes.z);
            end

            matchingZ=abs(xyzWorld(cam).Value(:,3) - ViewZ(cam)) < 0.1;
            xyCamera(cam).Value=xyCamera(cam).Value(matchingZ,:);
            xyzWorld(cam).Value=xyzWorld(cam).Value(matchingZ,:);
        end
    end    
end


%% Fits camera model for each camera


for cam=1:length(xyCamera)
    PointsCamera=xyCamera(cam).Value;
    WorldPoints=xyzWorld(cam).Value/1000;

    WorldPoints(:,3)=WorldPoints(:,3) - z0/1000;

    SensorSize_px=[str2double(Cameras{cam}.Attributes.Width) str2double(Cameras{cam}.Attributes.Height)];
    SensorSize_mm=SensorSize_px * str2double(Cameras{cam}.Attributes.PixelSizeMm) / 1000;
    [LensZlocation,cameraTarget, cameraSensorPosition] = FitCameraParameters_R01(PointsCamera, WorldPoints, SensorSize_px, SensorSize_mm, 1);


    figure;
    plot3([cameraSensorPosition(1) cameraTarget(1)],[cameraSensorPosition(2) cameraTarget(2)],[cameraSensorPosition(3) cameraTarget(3)],'k*-'); hold on;
    plot3(WorldPoints(:,1), WorldPoints(:,2), WorldPoints(:,3), 'b.');
    daspect([1 1 1])

end



