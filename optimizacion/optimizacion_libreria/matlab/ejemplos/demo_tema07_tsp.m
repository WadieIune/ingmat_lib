addpath(genpath('../'));
D = [0 10 15 20 25; 10 0 35 25 30; 15 35 0 30 20; 20 25 30 0 18; 25 30 20 18 0];
[r1,c1] = optimlib.tsp_fuerza_bruta(D,1);
[r2,c2] = optimlib.held_karp_tsp(D,1);
disp(r1); disp(c1); disp(r2); disp(c2);
