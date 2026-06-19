%% DEMO_INTEGRACION
clear; clc;
f = @(x) sin(x).*exp(-x);
a = 0; b = pi/2;
exacta = (1 - exp(-pi/2))/2;
for n = [4, 8]
    IT = trapecios_compuesto(f,a,b,n);
    IS = simpson_compuesto(f,a,b,n);
    IM = punto_medio_compuesto(f,a,b,n);
    fprintf('n=%d: trap=%.10f, simp=%.10f, medio=%.10f\n', n, IT, IS, IM);
    fprintf('      errores: %.3e %.3e %.3e\n', abs(IT-exacta), abs(IS-exacta), abs(IM-exacta));
end

[Igl,xgl,wgl] = gauss_legendre(@(x) exp(-x.^2),1,1.5,3); %#ok<ASGLU>
fprintf('Gauss-Legendre n=3: %.10f\n', Igl);

[Il,xl,wl] = gauss_laguerre(@(x) sin(x/10),3); %#ok<ASGLU>
fprintf('Gauss-Laguerre int exp(-x) sin(x/10) dx: %.10f\n', Il);

[Ih,xh,wh] = gauss_hermite(@abs,4); %#ok<ASGLU>
fprintf('Gauss-Hermite int exp(-x^2)|x| dx: %.10f\n', Ih);
