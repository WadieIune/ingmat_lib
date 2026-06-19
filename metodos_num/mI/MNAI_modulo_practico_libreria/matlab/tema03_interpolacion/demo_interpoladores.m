%% DEMO_INTERPOLADORES
% Compara los interpoladores del tema: Newton, Lagrange, Hermite y splines.
clear; clc; close all;

f  = @(x) 1./(1 + 25*x.^2);      % funcion de Runge
df = @(x) -50*x./(1 + 25*x.^2).^2;
xi = linspace(-1, 1, 9);
fi = f(xi);
dfi = df(xi);
xq = linspace(-1, 1, 500);

% Newton y Lagrange
[coefN, tablaN] = newton_divididas(xi, fi); %#ok<NASGU>
y_newton = newton_evalua(coefN, xi, xq);
y_lagrange = lagrange_evalua(xi, fi, xq);

% Hermite con derivadas conocidas
y_hermite = hermite_evalua(xi, fi, dfi, xq);

% Splines propios de la libreria
S_nat = spline_cubico_natural(xi, fi);
S_suj = spline_cubico_sujeto(xi, fi, dfi(1), dfi(end));
y_spline_nat = spline_evalua(S_nat, xq);
y_spline_suj = spline_evalua(S_suj, xq);

% Interpoladores de MATLAB por tramos, utiles como referencia practica
y_lineal = interp1(xi, fi, xq, 'linear');
y_pchip = interp1(xi, fi, xq, 'pchip');
y_spline_matlab = interp1(xi, fi, xq, 'spline');

figure;
plot(xq, f(xq), 'k-', 'LineWidth', 1.5); hold on;
plot(xi, fi, 'ko', 'MarkerFaceColor','k');
plot(xq, y_newton, '--', xq, y_lagrange, ':', xq, y_hermite, '-.');
plot(xq, y_spline_nat, xq, y_spline_suj, xq, y_lineal, xq, y_pchip, xq, y_spline_matlab);
grid on; xlabel('x'); ylabel('y');
title('Comparacion de interpoladores');
legend('f(x)','datos','Newton','Lagrange','Hermite','Spline natural','Spline sujeto','Lineal','PCHIP','Spline MATLAB','Location','best');

fprintf('Max |Newton-Lagrange| = %.3e\n', max(abs(y_newton - y_lagrange)));
fprintf('Ejemplo completado. Revise la figura generada.\n');
