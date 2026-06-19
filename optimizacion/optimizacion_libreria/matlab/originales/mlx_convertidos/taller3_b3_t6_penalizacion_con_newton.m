% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definimos la función objetivo y las restricciones de igualdad
f = @(x) x(1)^2 + x(2)^2; % Función objetivo a minimizar
g = @(x) x(1) + x(2) - 1; % Restricción de igualdad g(x)=0

% Definimos la función de penalización para las restricciones de igualdad
penalty = @(x) g(x)^2;

% Función penalizada
rho = 1;    % Inicialización del parámetro de penalización
beta = 100; % Factor de incremento de rho (por ejemplo, multiplicar por 100 en cada iteración)
F_penalized = @(x) f(x) + rho * penalty(x);

% Punto inicial
x0 = [40, 40];
delta = 1e-10; % Tolerancia para la condición de penalización
max_iter = 100;

% Inicializar una tabla para registrar las iteraciones
iter_table = table([], [], [], [], [], 'VariableNames', {'Iteración', 'x1', 'x2', 'Valor_F_objetivo', 'Factor_penalización'});

% Inicializar un arreglo para la gráfica
x_history = [];
fval_history = [];

% Agregar la iteración inicial a la tabla
iter_table = [iter_table; {0, x0(1), x0(2), f(x0),0}];
x_history = [x_history; x0];
fval_history = [fval_history; f(x0)];

% Bucle while para iterar hasta que la penalización sea menor que delta
iter = 0;
% while norm(g(x0)) > delta && iter < max_iter
while norm(penalty(x0)) > delta && iter < max_iter
    % Optimización con el método de Newton
    [x_opt, fval] = newton_method(F_penalized, x0);
    
    % Registrar los resultados en la tabla
    iter = iter + 1;
    iter_table = [iter_table; {iter, x_opt(1), x_opt(2), fval, rho}];
    x_history = [x_history; x_opt];
    fval_history = [fval_history; fval];
       
    % Aumentar el parámetro de penalización
    rho = beta * rho;
    F_penalized = @(x) f(x) + rho * penalty(x);
    
    % Actualizar el punto inicial para la siguiente iteración
    x0 = x_opt;
end

% Mostrar la tabla de iteraciones
disp(iter_table);

% Mostrar resultados
disp('Solución óptima encontrada:');
disp(x_opt);
disp(['Valor de la función objetivo: ', num2str(fval)]);

function [x_opt, fval] = newton_method(F, x0)
    % Método de Newton para la optimización de una función sin restricciones
    syms x1 x2
    x_sym = [x1; x2];
    grad_F = gradient(F(x_sym), x_sym);
    H_F = hessian(F(x_sym), x_sym);
    
    % Convertir el gradiente y el Hessiano a funciones anónimas
    grad_F_func = matlabFunction(grad_F, 'Vars', {x_sym});
    H_F_func = matlabFunction(H_F, 'Vars', {x_sym});
    
    % Configuración inicial
    x = x0';
    tol = 1e-6;
    max_iter_newton = 100;
    iter_newton = 0;
    
    % Bucle del método de Newton
    while norm(grad_F_func(x)) > tol && iter_newton < max_iter_newton
        % Evaluar el gradiente y el Hessiano en el punto actual
        grad_eval = grad_F_func(x);
        H_eval = H_F_func(x);
        
        % Actualización de Newton
        x = x - H_eval \ grad_eval;
        
        iter_newton = iter_newton + 1;
    end
    
    x_opt = x';
    fval = F(x_opt);
end
