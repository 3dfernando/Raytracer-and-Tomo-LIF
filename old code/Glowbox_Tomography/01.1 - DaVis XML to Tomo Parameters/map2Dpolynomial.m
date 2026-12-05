function Xw=map2Dpolynomial(a, Xc, Yc)
    %This fits the polynomial by least squares
    %Xc: Camera x coordinates, px, Nx1
    %Yc: Camera y coordinates, px, Nx1
    %a: Polynomial coefficients, in order, 10x1

    M=[ones(size(Xc)), Xc, Xc.^2, Xc.^3, Yc, Yc.^2, Yc.^3, Xc.*Yc, Xc.*Xc.*Yc, Xc.*Yc.*Yc];
    Xw=M*a;

end