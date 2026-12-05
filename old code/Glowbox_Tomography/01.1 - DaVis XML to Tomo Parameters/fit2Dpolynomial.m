function a=fit2Dpolynomial(Xw, Xc, Yc)
    %This fits the polynomial by least squares
    %Xc: Camera x coordinates, px, Nx1
    %Yc: Camera y coordinates, px, Nx1
    %Xw: World x or y coordinates, mm, Nx1

    M=[ones(size(Xc)), Xc, Xc.^2, Xc.^3, Yc, Yc.^2, Yc.^3, Xc.*Yc, Xc.*Xc.*Yc, Xc.*Yc.*Yc];
    a=pinv(M)*Xw;

end