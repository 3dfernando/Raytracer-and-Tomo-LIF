function PointsCamera=WorldToCamera(PointsWorld, SensorSize_px, SensorSize_m, LensZlocation,cameraTarget, cameraSensorPosition)
    %This function converts the Nx3 array PointsWorld (points in the 3D world coordinates) into a Nx2 array PointsCamera
    %(points in the 2D pixel space) by using the camera parameters provided.
    %Parameters:
    %SensorSize_px = [width height] in px
    %SensorSize_m = [width height] in m
    %Fnumber = lens f number in m
    %LensZlocation = lens location w.r.t. sensor in m
    %lensFocalLength = lens focal length in m
    %cameraTarget = position of the camera target in 3D, m (3 x 1 matrix)
    %cameraSensorPosition = position of the camera sensor in 3D, m (3 x 1 matrix)

    if size(cameraSensorPosition,1)~=3 || size(cameraTarget,1)~=3
        error('cameraSensorPosition and cameraTarget have to be 3x1');
    end

    %Camera rotation matrix (see "Implementation of Rik's answer" at
    %https://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d)
    ssc = @(v) [0 -v(3) v(2); v(3) 0 -v(1); -v(2) v(1) 0];
    RU = @(A,B) eye(3) + ssc(cross(A,B)) + ssc(cross(A,B))^2*(1-dot(A,B))/(norm(cross(A,B))^2);

    csp=(cameraSensorPosition-cameraTarget)/norm(cameraSensorPosition-cameraTarget);
    R=RU([0; 0; 1], csp); %Rotation matrix
    T=cameraSensorPosition; %Translation vector

    PointsCamera=zeros(size(PointsWorld,1),2);
    for i=1:size(PointsWorld,1)
        W=PointsWorld(i,:)';
        TminusW=T-W;
        CoordsCamera=R'*TminusW; %In physical space

        Phi1=(0 - CoordsCamera(1))/(CoordsCamera(3) - LensZlocation);
        Theta1=(0 - CoordsCamera(2))/(CoordsCamera(3) - LensZlocation); %pinhole model (lens diameter = 0)
    
        CamX = Phi1 * LensZlocation;
        CamY = Theta1 * LensZlocation;

        PointsCamera(i,1)=((CamX/SensorSize_m(1) + 0.5) * SensorSize_px(1));
        PointsCamera(i,2)=((CamY/SensorSize_m(2) + 0.5) * SensorSize_px(2));
    end
end