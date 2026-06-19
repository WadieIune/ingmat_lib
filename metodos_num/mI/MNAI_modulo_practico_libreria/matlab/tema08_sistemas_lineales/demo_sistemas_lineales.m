%% DEMO_SISTEMAS_LINEALES
clear; clc;
A=[10 -1 2 0; -1 11 -1 3; 2 -1 10 -1; 0 3 -1 8];
b=[6;25;-11;15]; x0=zeros(4,1); tol=1e-3; maxiter=50;
[xJ,itJ] = Jacobi(A,b,x0,tol,maxiter);
[xG,itG] = Gauss_Seidel(A,b,x0,tol,maxiter);
[xS,itS] = SOR(1.1,A,b,x0,tol,maxiter);
fprintf('Jacobi it=%d, error=%.3e\n', itJ, norm(A\b-xJ,inf));
fprintf('Gauss-Seidel it=%d, error=%.3e\n', itG, norm(A\b-xG,inf));
fprintf('SOR it=%d, error=%.3e\n', itS, norm(A\b-xS,inf));
[rj,rgs] = radio_espectral_jacobi_gs(A);
fprintf('rho Jacobi=%.4f, rho GS=%.4f\n', rj, rgs);
