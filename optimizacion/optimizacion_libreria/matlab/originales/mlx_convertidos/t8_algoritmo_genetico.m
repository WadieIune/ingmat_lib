% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definir la función objetivo
% En este caso, queremos maximizar f(x) = x * sin(10 * pi * x) + 1
% Dado que ga() en MATLAB minimiza, maximizamos multiplicando por -1.
objective = @(x) -(x .* sin(10 * pi * x) + 1);

% Definir los límites de las variables (x entre 0 y 2)
lb = 0;  % Límite inferior
ub = 2;  % Límite superior

% Utilizar el solver 'ga' con opciones configuradas
% Configuración del algoritmo genético usando gaoptimset
options = gaoptimset('Display', 'iter', 'PlotFcns', {@gaplotbestf, @gaplotbestindiv});

% Ejecutar el algoritmo genético
[x_opt, fval] = ga(objective, 1, [], [], [], [], lb, ub, [], options);

% Mostrar los resultados
disp('Mejor solución encontrada (x óptimo):');
disp(x_opt);
disp('Valor de la función objetivo en x óptimo:');
disp(-fval);  % Cambiar signo para mostrar el valor máximo, ya que lo minimizamos

% Graficar la función original y la solución obtenida
x_values = linspace(0, 2, 1000);  % Valores de x en el rango [0, 2]
y_values = x_values .* sin(10 * pi * x_values) + 1;  % Evaluar f(x)

figure;
plot(x_values, y_values, 'b-', 'LineWidth', 2);  % Gráfico de f(x)
hold on;
plot(x_opt, -fval, 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');  % Punto óptimo
title('Optimización de f(x) = x * sin(10 * pi * x) + 1 usando un algoritmo genético');
xlabel('x');
ylabel('f(x)');
legend('f(x)', 'Mejor solución encontrada', 'Location', 'northwest');  % Posicionar la leyenda en la esquina noroeste
grid on;
hold off;
