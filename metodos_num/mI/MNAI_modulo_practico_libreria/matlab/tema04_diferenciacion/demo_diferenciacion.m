%% DEMO_DIFERENCIACION
clear; clc; close all;
f = @(x) x.^2.*exp(-x);
df_exacta = @(x) exp(-x).*(2*x - x.^2);
x = 0.5; h = 0.1;

metodos = {
    'progresiva',1;
    'progresiva',2;
    'regresiva',1;
    'regresiva',2;
    'central',2;
    'central',4};

fprintf('Aproximacion de f''(%.2f), exacta = %.12f\n', x, df_exacta(x));
for i = 1:size(metodos,1)
    val = derivada_finita(f,x,h,1,metodos{i,1},metodos{i,2});
    fprintf('%12s O(h^%d): %.12f error %.3e\n', metodos{i,1}, metodos{i,2}, val, abs(val-df_exacta(x)));
end

aprox = @(hh) derivada_finita(@log,1.8,hh,1,'progresiva',1);
R = richardson(aprox, 0.1, 4, 1, 'todos');
disp('Tabla Richardson para d/dx log(x) en x=1.8:'); disp(R);
