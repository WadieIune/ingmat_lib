% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Función objetivo
f = @(x) (x - 2).^2 + sin(x + 3); % La función a minimizar

% Parámetros iniciales
a = 0;        % Límite inferior del intervalo
b = 5;        % Límite superior del intervalo
delta = 1e-6; % Tolerancia deseada

% Generar la sucesión de Fibonacci
F = [1, 1]; % Sucesión inicial
while F(end) < (b - a) / delta
    F(end + 1) = F(end) + F(end - 1); % Agregar el siguiente número de Fibonacci
end
N = length(F); % Número total de iteraciones necesarias (se requieren N-2)

% Inicializar puntos internos
w = (F(N-1)/F(N)) * (b - a);
xa = b - w; % Primer punto interno
xb = a + w; % Segundo punto interno

% Evaluar la función en los puntos
fa = f(xa);
fb = f(xb);

% Realizar iteraciones del método de Fibonacci
for k = 1:N-2  % Criterio de parada k=N-2
    
    % Actualizar el intervalo según las evaluaciones
    if fa > fb
        % x* está en el subintervalo de la derecha I=[xa,b]
        a = xa;
        xa = xb;  fa = fb;   
        xb = a + (F(N-k-1)/F(N-k)) * (b - a);
        fb = f(xb);
    else
        % x* está en el subintervalo de la izquierda I=[a,xb]
        b = xb;
        xb = xa;  fb = fa;
        xa = b - (F(N-k-1)/F(N-k)) * (b - a);
        fa = f(xa);
    end
end

% Aproximación final del mínimo
x_opt = (a + b) / 2; % Punto óptimo como el punto medio del intervalo final
f_opt = f(x_opt);    % Valor mínimo de la función

% Mostrar resultados
fprintf('El valor óptimo de x es: %.4f\n', x_opt);
fprintf('El valor óptimo de f(x) es: %.4f\n', f_opt);

% Graficar la función y el intervalo final
x_vals = linspace(0, 5, 1000); % Puntos para graficar
y_vals = f(x_vals); % Evaluar la función en los puntos

figure;
plot(x_vals, y_vals, 'LineWidth', 1.5); % Graficar la función
hold on;
plot(x_opt, f_opt, 'ro', 'MarkerSize', 8, 'LineWidth', 1.5); % Punto óptimo
title('Método de Búsqueda de Fibonacci');
xlabel('$x$', 'Interpreter',"latex");
ylabel('$f(x)$', 'Interpreter',"latex");
grid on;
