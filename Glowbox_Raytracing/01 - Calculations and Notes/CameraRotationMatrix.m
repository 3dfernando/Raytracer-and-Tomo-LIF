clear; clc; close all;

syms a1 a2 a3
syms b1 b2 b3


A=[0; 0; 1];
B=[b1; b2; b3];
assume(B,'real');

ssc = @(v) [0 -v(3) v(2); v(3) 0 -v(1); -v(2) v(1) 0];
RU = @(A,B) eye(3) + ssc(cross(A,B)) + ssc(cross(A,B))^2*(1-dot(A,B))/(norm(cross(A,B))^2);

RotMatrix=RU(A,B);
RotMatrix=simplify(RotMatrix,10);

latex(RotMatrix)


