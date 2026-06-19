addpath(genpath('../'));
f = @(x) -(sin(2*x(1))+cos(x(2)));
[xbest,fbest] = optimlib.pso(f,[-pi pi; -pi pi],50,50,0.7,1.4,1.4,false);
disp(xbest); disp(-fbest);
D = [0 10 15 20 25; 10 0 35 25 30; 15 35 0 30 20; 20 25 30 0 18; 25 30 20 18 0];
[r,c] = optimlib.aco_tsp(D,20,40,1,2,0.5,1,1);
disp(r); disp(c);
