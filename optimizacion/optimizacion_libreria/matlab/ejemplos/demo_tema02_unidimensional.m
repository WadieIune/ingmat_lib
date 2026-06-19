addpath(genpath('../'));
f = @(x) x.^4 - 0.25;
[xd,fd] = optimlib.busqueda_dicotomica(f,-0.5,1,1e-3,1e-5);
[xa,fa] = optimlib.busqueda_aurea(f,-0.5,1,1e-5);
[xf,ff] = optimlib.busqueda_fibonacci(f,-0.5,1,1e-5);
df = @(x) 4*x.^3 + 3*x.^2 - 4*x - 4;
d2f = @(x) 12*x.^2 + 6*x - 4;
[xn,fn] = optimlib.newton_1d(df,d2f,0.5,1e-10,100,@(x) x.^4+x.^3-2*x.^2-4*x+1);
disp(table([xd;xa;xf;xn],[fd;fa;ff;fn],'VariableNames',{'x','f'}));
