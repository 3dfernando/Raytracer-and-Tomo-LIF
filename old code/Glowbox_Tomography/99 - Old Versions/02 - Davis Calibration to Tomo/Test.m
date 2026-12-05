clear;


%% Test 1: Generate calibration points in world coords and make an image out of it
i=0;
for xx=linspace(-0.04, 0.04, 11)
    for yy=linspace(-0.04, 0.04, 11)
        zz=0; i=i+1;
        WorldPoints(i,:)=[xx; yy ; zz];
    end
end

plot(WorldPoints(:,1),WorldPoints(:,2),'k.')

PointsCamera=WorldToCamera(WorldPoints, [1024 1024], [0.015 0.015], 0.116, [0; 0; 0], [-0.9905; 0.7196; 0.5]);

Img=zeros(1024,1024);
for i=1:size(PointsCamera,1)
    Img(floor(PointsCamera(i,2)),floor(PointsCamera(i,1)))=1;
end

imagesc(Img); daspect([1 1 1]); hold on;
plot(PointsCamera(:,1),PointsCamera(:,2),'k.'); daspect([1 1 1])


%% Test 2: Fit camera calibration parameters given (x,y) locations for camera points


[LensZlocation,cameraTarget, cameraSensorPosition] = FitCameraParameters(PointsCamera, WorldPoints, [1024 1024], [0.015 0.015], 10);

figure;
plot3([cameraSensorPosition(1) cameraTarget(1)],[cameraSensorPosition(2) cameraTarget(2)],[cameraSensorPosition(3) cameraTarget(3)],'k*-'); hold on;
plot3([-0.9905 0],[0.7196 0],[0.5 0],'b*-'); 
daspect([1 1 1])


PointsCamera2=WorldToCamera(WorldPoints, [1024 1024], [0.015 0.015], LensZlocation, cameraTarget, cameraSensorPosition);

figure;
plot(PointsCamera(:,1),PointsCamera(:,2),'k.'); hold on;daspect([1 1 1])
plot(PointsCamera2(:,1),PointsCamera2(:,2),'bo');





