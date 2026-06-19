% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definir la función objetivo, su gradiente y su Hessiana

% Función objetivo f(x1, x2)
f = @(x) (x(1) - 2)^2 + (x(2) - 3)^2 + exp(x(1)^2 + x(2)^2);

% Gradiente de la función objetivo
grad_f = @(x) [2*(x(1) - 2) + 2*x(1)*exp(x(1)^2 + x(2)^2);
               2*(x(2) - 3) + 2*x(2)*exp(x(1)^2 + x(2)^2)];

% Matriz Hessiana de la función objetivo
hess_f = @(x) [2 + 2*exp(x(1)^2 + x(2)^2) + 4*x(1)^2*exp(x(1)^2 + x(2)^2), ...
               4*x(1)*x(2)*exp(x(1)^2 + x(2)^2);
               4*x(1)*x(2)*exp(x(1)^2 + x(2)^2), ...
               2 + 2*exp(x(1)^2 + x(2)^2) + 4*x(2)^2*exp(x(1)^2 + x(2)^2)];

% Mostrar la ecuación de la función
disp('Función a minimizar: f(x_1, x_2) = (x_1 - 2)^2 + (x_2 - 3)^2 + e^{x_1^2 + x_2^2}');

%% Paso 1: Inicializar el algoritmo

% Punto inicial x0
x0 = [0; 0];  % Iniciamos en el origen [x1, x2]

% Tolerancia y número máximo de iteraciones
delta = 1e-6;
max_iter = 100;
iter = 0;

% Inicializar error
error_1 = delta + 1;  % Error basado en la diferencia entre dos iteraciones sucesivas ||x_{k+1}-x_{k}||
error_2 = delta + 1;  % Error basado en el gradiente ||grad_f(x_{k+1})||
x_k = x0;
x_hist = x_k';  % Historial de puntos para graficar

% Inicializar tabla para guardar resultados por iteración
tabla_iteraciones = [];

%% Implementación del Método de Newton

while (error_1 > delta || error_2 > delta) && iter < max_iter
    iter = iter + 1;
    
    %% Paso 2: Calcular el gradiente, la Hessiana y la inversa de la Hessiana en el punto actual
    gradiente = grad_f(x_k);
    hessiana = hess_f(x_k);
    ihessiana = inv(hessiana);
    
    %% Paso 3: Actualizar el punto
    x_k_plus_1 = x_k - ihessiana * gradiente;
    
    % Calcular el error actual
    error_1 = norm(x_k_plus_1 - x_k);
    error_2 = norm(grad_f(x_k_plus_1));
    
    % Guardar resultados en cada iteración en la tabla
    tabla_iteraciones = [tabla_iteraciones; iter, x_k(1), x_k(2), f(x_k), error_1, error_2];
    
    % Actualizar x_k y guardar el historial
    x_k = x_k_plus_1;
    x_hist = [x_hist; x_k'];  % Guardar el nuevo punto en el historial
end

%% Paso 4: Imprimir resultados

% Mostrar la tabla con las iteraciones
T = array2table(tabla_iteraciones, 'VariableNames', {'Iteración', 'x_1', 'x_2', 'f(x_1, x_2)', 'Error_1', 'Error_2'});
disp(T);

% Mostrar la solución
x_opt = x_k; fval = f(x_opt);
fprintf('Solución óptima encontrada en la iteración %d:\n', iter);
disp(['x_1 = ', num2str(x_opt(1))]);
disp(['x_2 = ', num2str(x_opt(2))]);
disp(['Valor mínimo de f(x_1, x_2) = ', num2str(fval)]);
