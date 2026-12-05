clear; clc; close all;

I=imread('Sample Images\Camera_1_I2_Frame1.tif');


XML=xml2struct('Calibration.xml');

cam=1;
Cmap=XML.Calibration.CoordinateSystemsForEachView.CoordinateSystem.CoordinateMapper{1,cam};
Scales=Cmap.PolynomialParameters.Scales;
Pmap=Cmap.PolynomialParameters.PolynomialMapping;


%
[xWorld, yWorld]=meshgrid(-25:5:25, -25:5:25);
[xWorld, yWorld]=meshgrid(-50:5:50, -50:5:50);
xWorld=xWorld(:); yWorld=yWorld(:);

%1. Normalizes with scales
xPrime=(xWorld-str2double(Scales.LinearScaleX.Attributes.OffsetMm))/str2double(Scales.LinearScaleX.Attributes.FactorMmPerPixel);
yPrime=(yWorld-str2double(Scales.LinearScaleY.Attributes.OffsetMm))/str2double(Scales.LinearScaleY.Attributes.FactorMmPerPixel);

%2. Computes s, t dx, dy
Plane=8;
s0=str2double(Pmap{Plane}.Origin.Attributes.s_o); t0=str2double(Pmap{Plane}.Origin.Attributes.t_o);
nx=str2double(Pmap{Plane}.NormalisationFactor.Attributes.nx); ny=str2double(Pmap{Plane}.NormalisationFactor.Attributes.ny);

s=2*(xPrime-s0)/nx; t=2*(yPrime-t0)/ny;
aCoeff=Pmap{Plane}.Polynomial3rdOrder.CoefficientsA.Attributes;
bCoeff=Pmap{Plane}.Polynomial3rdOrder.CoefficientsB.Attributes;
dx=str2double(aCoeff.a_o) + str2double(aCoeff.a_s) * s + str2double(aCoeff.a_s2) * (s.^2) + str2double(aCoeff.a_s3) * (s.^3) + ...
   str2double(aCoeff.a_t) * t + str2double(aCoeff.a_t2) * (t.^2) + str2double(aCoeff.a_t3) * (t.^3) + str2double(aCoeff.a_st) * (s.*t) + ...
   str2double(aCoeff.a_s2t) * (s.*s.*t) + str2double(aCoeff.a_st2) * (s.*t.*t);
dy=str2double(bCoeff.b_o) + str2double(bCoeff.b_s) * s + str2double(bCoeff.b_s2) * (s.^2) + str2double(bCoeff.b_s3) * (s.^3) + ...
   str2double(bCoeff.b_t) * t + str2double(bCoeff.b_t2) * (t.^2) + str2double(bCoeff.b_t3) * (t.^3) + str2double(bCoeff.b_st) * (s.*t) + ...
   str2double(bCoeff.b_s2t) * (s.*s.*t) + str2double(bCoeff.b_st2) * (s.*t.*t);

xCamera=xPrime-dx;
yCamera=yPrime-dy;
%

imagesc(I); colormap gray; daspect([1 1 1]); caxis([0 800]); hold on
plot(xCamera,yCamera,'b*')
plot(xPrime,yPrime,'bo')

stop;
%% Here we'll see how accurate is to fit a polynomial to the backward projection function.

pFitX=fit2Dpolynomial(xWorld, xCamera, yCamera); %Test functions to get the polynomial coefficients. (They work well)
pFitY=fit2Dpolynomial(yWorld, xCamera, yCamera);

xWorld_fit=map2Dpolynomial(pFitX, xCamera, yCamera);
yWorld_fit=map2Dpolynomial(pFitY, xCamera, yCamera);

errX=xWorld-xWorld_fit;
errY=yWorld-yWorld_fit;

err=sqrt(errX.^2+errY.^2);
mean(err)


plot(xWorld,yWorld,'k*'); hold on
plot(xWorld_fit,yWorld_fit,'ko');


