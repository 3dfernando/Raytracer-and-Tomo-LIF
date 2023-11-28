clear; clc; close all;

syms x_w y_w o_x o_y f_x f_y s_0 t_0 n_x n_y real
syms a_0 a_s a_s2 a_s3 a_t a_t2 a_t3 a_st a_st2 a_s2t real 
syms b_0 b_s b_s2 b_s3 b_t b_t2 b_t3 b_st b_st2 b_s2t real 
syms x_c y_c real

xPrime=(x_w-o_x)/f_x; yPrime=(y_w-o_y)/f_y;
s=2*(xPrime-s_0)/n_x; t=2*(yPrime-t_0)/n_y;

dx=a_0+a_s*s+a_s2*(s^2)+a_s3*(s^3)+a_t*t+a_t2*(t^2)+a_t3*(t^3)+a_st*s*t+a_st2*(s*t*t)+a_s2t*(s*s*t);
dy=b_0+b_s*s+b_s2*(s^2)+b_s3*(s^3)+b_t*t+b_t2*(t^2)+b_t3*(t^3)+b_st*s*t+b_st2*(s*t*t)+b_s2t*(s*s*t);

eqx=x_c==(xPrime-dx);
eqy=y_c==(yPrime-dy);

sol_x=simplify(solve([eqx eqy],[x_w y_w]),10);%backward transform solution (Matlab won't solve it)




