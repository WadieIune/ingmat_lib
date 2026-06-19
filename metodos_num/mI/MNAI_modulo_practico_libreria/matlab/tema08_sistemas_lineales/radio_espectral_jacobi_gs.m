function [rhoJ, rhoGS] = radio_espectral_jacobi_gs(A)
%RADIO_ESPECTRAL_JACOBI_GS Radios espectrales de las matrices de iteracion.

D = diag(diag(A)); L = tril(A,-1); U = triu(A,1);
HJ = -D\(L+U);
HGS = -(D+L)\U;
rhoJ = max(abs(eig(HJ)));
rhoGS = max(abs(eig(HGS)));
end
