clear; clc; close all;

XML=xml2struct('Calibration.xml');
SaveFile='PinholeCalibration.conf';

% XML=xml2struct('CalibrationPolynomial.xml');
% SaveFile='PolynomialCalibration.conf';

fclose('all')
fid=fopen(SaveFile,'w');

if strcmp("Polynomial3rdOrder", XML.Calibration.CoordinateSystemsForEachView.CoordinateSystem.CoordinateMapper{1,1}.Attributes.Type)
    %Uses polynomial model
    fwrite(fid,['##Parameters from DaVis Polynomial Calibration##' newline]);
    fwrite(fid, ['CameraModel Polynomial' newline]);
    fwrite(fid,['Camera Plane zPosition[mm] ox fx oy fy s0 t0 nx ny a0 as as2 as3 at at2 at3 ast ast2 as2t b0 bs bs2 bs3 bt bt2 bt3 bst bst2 bs2t' newline]);
    
    Csys=XML.Calibration.CoordinateSystemsForEachView.CoordinateSystem.CoordinateMapper;
    for cam=1:length(Csys)
        Cmap=Csys{1,cam};
        Scales=Cmap.PolynomialParameters.Scales;
        Pmap=Cmap.PolynomialParameters.PolynomialMapping;
    
        for Plane=1:length(Pmap)
            zPos=str2double(Pmap{Plane}.ZPosition.Attributes.Value) * str2double(Scales.LinearScaleZ.Attributes.FactorMmPerPixel)+str2double(Scales.LinearScaleZ.Attributes.OffsetMm);
            
            ox=Scales.LinearScaleX.Attributes.OffsetMm; fx=Scales.LinearScaleX.Attributes.FactorMmPerPixel;
            oy=Scales.LinearScaleY.Attributes.OffsetMm; fy=Scales.LinearScaleY.Attributes.FactorMmPerPixel;
    
            s0=Pmap{Plane}.Origin.Attributes.s_o; t0=Pmap{Plane}.Origin.Attributes.t_o;
            nx=Pmap{Plane}.NormalisationFactor.Attributes.nx; ny=Pmap{Plane}.NormalisationFactor.Attributes.ny;
    
            aCoeff=Pmap{Plane}.Polynomial3rdOrder.CoefficientsA.Attributes;
            bCoeff=Pmap{Plane}.Polynomial3rdOrder.CoefficientsB.Attributes;
    
            a0=aCoeff.a_o;
            as=aCoeff.a_s;
            as2=aCoeff.a_s2;
            as3=aCoeff.a_s3;
            at=aCoeff.a_t;
            at2=aCoeff.a_t2;
            at3=aCoeff.a_t3;
            ast=aCoeff.a_st;
            ast2=aCoeff.a_st2;
            as2t=aCoeff.a_s2t;
    
            b0=bCoeff.b_o;
            bs=bCoeff.b_s;
            bs2=bCoeff.b_s2;
            bs3=bCoeff.b_s3;
            bt=bCoeff.b_t;
            bt2=bCoeff.b_t2;
            bt3=bCoeff.b_t3;
            bst=bCoeff.b_st;
            bst2=bCoeff.b_st2;
            bs2t=bCoeff.b_s2t;
    
            newLine=[num2str(cam) ' ' num2str(Plane) ' ' num2str(zPos) ' ' ox ' ' fx ' ' oy ' ' fy ' ' s0 ' ' t0 ' ' nx ' ' ny ...
                 ' ' a0 ' ' as ' ' as2 ' ' as3 ' ' at ' ' at2 ' ' at3 ' ' ast ' ' ast2 ' ' as2t ...
                 ' ' b0 ' ' bs ' ' bs2 ' ' bs3 ' ' bt ' ' bt2 ' ' bt3 ' ' bst ' ' bst2 ' ' bs2t newline];
            fwrite(fid, newLine);
        end
    end

elseif strcmp("PinholeOpenCV", XML.Calibration.CoordinateSystemsForEachView.CoordinateSystem.CoordinateMapper{1,1}.Attributes.Type)
    %Uses pinhole model
    fwrite(fid,['##Parameters from DaVis Pinhole (OpenCV) Calibration##' newline]);
    fwrite(fid, ['CameraModel Pinhole' newline]);
    fwrite(fid,['Camera rx ry rz tx ty tz fx fy spx x0 y0 k1 k2 p1 p2' newline]);
    
    Csys=XML.Calibration.CoordinateSystemsForEachView.CoordinateSystem.CoordinateMapper;
    for cam=1:length(Csys)
        Cmap=Csys{1,cam};
        
        rx = Cmap.PinholeParameters.ExternalCameraParameters.RotationAngles.Attributes.Rx;
        ry = Cmap.PinholeParameters.ExternalCameraParameters.RotationAngles.Attributes.Ry;
        rz = Cmap.PinholeParameters.ExternalCameraParameters.RotationAngles.Attributes.Rz;

        tx = Cmap.PinholeParameters.ExternalCameraParameters.TranslationMm.Attributes.Tx;
        ty = Cmap.PinholeParameters.ExternalCameraParameters.TranslationMm.Attributes.Ty;
        tz = Cmap.PinholeParameters.ExternalCameraParameters.TranslationMm.Attributes.Tz;

        fx = Cmap.PinholeParameters.InternalCameraParameters.FocalLengthPixel.Attributes.x;
        fy = Cmap.PinholeParameters.InternalCameraParameters.FocalLengthPixel.Attributes.y;
        spx = Cmap.PinholeParameters.InternalCameraParameters.SensorPixelSizeMm.Attributes.Value;
        x0 = Cmap.PinholeParameters.InternalCameraParameters.PrincipalPoint.Attributes.x;
        y0 = Cmap.PinholeParameters.InternalCameraParameters.PrincipalPoint.Attributes.y;

        k1 = Cmap.PinholeParameters.InternalCameraParameters.RadialDistortion.Attributes.radialDistortionCoefficient1;
        k2 = Cmap.PinholeParameters.InternalCameraParameters.RadialDistortion.Attributes.radialDistortionCoefficient2;
        p1 = Cmap.PinholeParameters.InternalCameraParameters.TangentialDistortion.Attributes.tangentialDistortionCoefficient1;
        p2 = Cmap.PinholeParameters.InternalCameraParameters.TangentialDistortion.Attributes.tangentialDistortionCoefficient2;

        newLine=[num2str(cam) ' ' rx ' ' ry ' ' rz ' ' tx ' ' ty ' ' tz ' ' fx ' ' fy ...
             ' ' spx ' ' x0 ' ' y0 ' ' k1 ' ' k2 ' ' p1 ' ' p2 newline];
        fwrite(fid, newLine);
    end

end
fclose(fid)


