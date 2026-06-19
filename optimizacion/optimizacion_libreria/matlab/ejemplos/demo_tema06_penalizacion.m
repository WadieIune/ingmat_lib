addpath(genpath('../'));
f = @(x) x(1)^2 + x(2)^2;
h = @(x) x(1)+x(2)-1;
[x,z,info] = optimlib.penalizacion(f,{h},[40;40],1,100,1e-6,8);
disp(x); disp(z); disp(info.violacion);
