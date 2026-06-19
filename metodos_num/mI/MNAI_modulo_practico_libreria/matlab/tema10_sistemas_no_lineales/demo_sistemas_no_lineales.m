%% DEMO_SISTEMAS_NO_LINEALES
clear; clc;
x0 = [2; -1]; tol = 1e-12; maxiter = 40;
[solN,itN,pN] = newton_sistema(@SistemaEjemplo,x0,tol,maxiter);
[solT,itT,pT] = traub_sistema(@SistemaEjemplo,x0,tol,maxiter);
[solG,itG,pG] = golden_ratio_sistema(@SistemaEjemplo,x0,1,tol,maxiter);
[solJ,itJ,pJ] = jarratt_sistema(@SistemaEjemplo,x0,tol,maxiter);
[solS,itS,pS] = simpson_sistema(@SistemaEjemplo,x0,tol,maxiter);
[solNA,itNA,pNA] = na_sistema(@SistemaEjemplo,x0,1,tol,maxiter);
[solRN,itRN,pRN] = rn_sistema(@SistemaEjemplo,x0,-1/2,3/2,tol,maxiter);
fprintf('Newton: sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solN, itN, pN(end));
fprintf('Traub:  sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solT, itT, pT(end));
fprintf('GR:     sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solG, itG, pG(end));
fprintf('Jarratt:sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solJ, itJ, pJ(end));
fprintf('Simpson:sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solS, itS, pS(end));
fprintf('NA:     sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solNA, itNA, pNA(end));
fprintf('RN:     sol=[%.8f %.8f], it=%d, ACOC=%.4f\n', solRN, itRN, pRN(end));
