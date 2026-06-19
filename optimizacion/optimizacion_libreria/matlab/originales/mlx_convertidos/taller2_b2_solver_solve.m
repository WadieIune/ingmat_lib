% Limpieza de la consola, variables y figuras
clc; clear; close all;

%% Paso 1: Definir el problema de optimización utilizando optimproblem

% Crear el problema de optimización
prob = optimproblem('ObjectiveSense', 'maximize');  % Definir el problema como de maximización

% Definir las variables de decisión
x = optimvar('x', 2, 'LowerBound', 0);  % Dos variables de decisión no negativas (x1 y x2)

% Definir la función objetivo
prob.Objective = 50 * x(1) + 40 * x(2);  % Maximizar Z = 50x1 + 40x2

% Definir las restricciones
prob.Constraints.cons1 = 4*x(1) + 3*x(2) <= 240;  % Restricción 1: 4x1 + 3x2 <= 240
prob.Constraints.cons2 = 2*x(1) + 3*x(2) <= 180;  % Restricción 2: 2x1 + 3x2 <= 180

% Mostrar el problema configurado
disp('Problema de optimización definido:');
show(prob);

%% Paso 2: Resolver el problema utilizando "solve"

% Resolver el problema de optimización
[sol, fval, exitflag, output] = solve(prob);

% Mostrar la solución
disp('Solución óptima:');
disp(sol.x);  % Valores óptimos de x1 y x2
disp('Valor óptimo de la función objetivo (maximizado):');
disp(fval);  % Valor de la función objetivo maximizada
