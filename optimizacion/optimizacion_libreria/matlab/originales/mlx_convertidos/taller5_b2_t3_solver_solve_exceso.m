% Limpiar la consola, variables y figuras
clc; clear; close all;

%% Paso 1: Definir el problema de optimización utilizando optimproblem

% Crear el problema de optimización
prob = optimproblem('ObjectiveSense', 'maximize');  % Definir el problema como de maximización

% Definir las variables de decisión
x = optimvar('x', 2, 'LowerBound', 0);  % Dos variables de decisión no negativas (x1 y x2)

% Definir la función objetivo
prob.Objective = 4 * x(1) + 6 * x(2);  % Maximizar Z

% Definir las restricciones
prob.Constraints.cons1 = x(1) + 2*x(2) <= 8;  % Restricción de material
prob.Constraints.cons2 = x(1) + x(2) <= 5;    % Restricción de mano de obra
prob.Constraints.cons3 = x(2) >= 2;           % Restricción de producción mínima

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
disp(fval);   % Valor de Z óptimo
