% Limpieza de la consola, variables y figuras
clc; clear; close all;

%% Definir la función objetivo y la restricción
syms x y lambda;

% Función objetivo
f = (x - 1)^2 + (y - 2)^2;

% Restricción
g = x^2 + y^2 - 1;

%% Definir la función Lagrangiana
L = f + lambda * g;

%% Calcular las derivadas parciales de la Lagrangiana
grad_L_x = diff(L, x);
grad_L_y = diff(L, y);
grad_L_lambda = diff(L, lambda);

%% Resolver el sistema de ecuaciones
% Crear el sistema de ecuaciones igualando las derivadas a cero
eqns = [grad_L_x == 0, grad_L_y == 0, grad_L_lambda == 0];
vars = [x, y, lambda];
solutions = solve(eqns, vars);

% Extraer soluciones
x_solutions = double(solutions.x);
y_solutions = double(solutions.y);
lambda_solutions = double(solutions.lambda);

% Mostrar las soluciones
disp('Puntos críticos:')
for i = 1:length(x_solutions)
    fprintf('x = %.4f, y = %.4f, lambda = %.4f\n', x_solutions(i), y_solutions(i), lambda_solutions(i));
end

%% Evaluar el valor de la función objetivo en los puntos críticos
f_critical = double(subs(f, {x, y}, {x_solutions, y_solutions}));

% Mostrar los valores de la función objetivo en los puntos críticos
disp('Valores de la función objetivo en los puntos críticos:')
disp(f_critical)

%% Calcular el Hessiano Orlado para clasificar los puntos críticos
% Definir el Hessiano de la Lagrangiana con respecto a x e y
H_L = [diff(grad_L_x, x), diff(grad_L_x, y); diff(grad_L_y, x), diff(grad_L_y, y)];

for i = 1:length(x_solutions)
    % Sustituir x, y y lambda en el Hessiano Orlado
    H_L_eval = double(subs(H_L, {x, y, lambda}, {x_solutions(i), y_solutions(i), lambda_solutions(i)}));
    grad_g = [diff(g, x); diff(g, y)];
    grad_g_eval = double(subs(grad_g, {x, y}, {x_solutions(i), y_solutions(i)}));
    
    % Crear el Hessiano Orlado
    H_orlado = [0, grad_g_eval.'; grad_g_eval, H_L_eval];
    
    % Mostrar el Hessiano Orlado
    fprintf('\nHessiano Orlado para el punto crítico (x = %.4f, y = %.4f):\n', x_solutions(i), y_solutions(i));
    disp(H_orlado);
    
    % Calculamos el determinante del Hessiano orlado
    det_H_orlado = det(H_orlado);
    
    % Mostramos el determinante del Hessiano orlado
    disp(['Determinante del Hessiano orlado: ', num2str(det_H_orlado)]);
    
    % Clasificación del punto crítico
    if det_H_orlado < 0
        disp('El punto crítico es un mínimo relativo.');
    elseif det_H_orlado > 0
        disp('El punto crítico es un máximo relativo.');
    else
        disp('El punto crítico es un punto de silla o requiere análisis adicional.');
    end    
end
