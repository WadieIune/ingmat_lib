% Limpieza de la consola, variables y figuras
clc; clear; close all;

%% Paso 1: Definir los datos del problema

% Función objetivo
% Maximizar Z = 50x1 + 40x2, se convierte en minimizar -Z = -50x1 - 40x2
f = [-50; -40];  % Vector de coeficientes de la función objetivo (para minimización)

% Restricciones
% 4x1 + 3x2 <= 240
% 2x1 + 3x2 <= 180
A = [4 3; 2 3];  % Coeficientes de las restricciones
b = [240; 180];  % Límite superior de las restricciones

% Restricciones de no negatividad
lb = [0; 0];  % Las variables x1, x2 deben ser mayores o iguales a cero

%% Paso 2: Utilizar el solver linprog

% linprog resuelve problemas de programación lineal de la forma:
% min f(x) sujeto a Ax <= b y lb <= x <= ub
[x_opt, fval, exitflag, output] = linprog(f, A, b, [], [], lb, []);

% Mostrar resultados
disp('Solución óptima:');
disp(x_opt);  % Valores de x1 y x2
disp('Valor óptimo de la función objetivo (maximizado):');
disp(-fval);  % fval es el valor minimizado, así que lo multiplicamos por -1
