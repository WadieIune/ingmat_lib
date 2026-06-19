addpath(genpath('../'));
D = [0 10 15 20 25; 10 0 35 25 30; 15 35 0 30 20; 20 25 30 0 18; 25 30 20 18 0];
[r,c] = optimlib.ga_tsp(D,30,50,0.2,1);
disp(r); disp(c);
[valBits,valFit,info] = optimlib.mochila_ga([7 9 10 10 8],[1 2 1.5 3 5],7,30,50,0.1);
disp(valBits); disp(valFit); disp(info.peso);
