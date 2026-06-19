addpath(genpath('../'));
c = [50 40];
A = [4 3; 2 3];
b = [240; 180];
[x,z,info] = optimlib.simplex_tablas(c,A,b,true);
disp(x); disp(z); disp(info.status);
