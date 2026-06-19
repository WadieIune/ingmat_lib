%% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definir la función objetivo y su gradiente

% Función objetivo f(x1, x2)
f = @(x) (x(1) - 2)^2 + (x(2) - 3)^2 + exp(x(1)^2 + x(2)^2);

% Gradiente de la función objetivo
grad_f = @(x) [2*(x(1) - 2) + 2*x(1)*exp(x(1)^2 + x(2)^2);
               2*(x(2) - 3) + 2*x(2)*exp(x(1)^2 + x(2)^2)];

% Mostrar la ecuación de la función
disp('Función a minimizar: f(x_1, x_2) = (x_1 - 2)^2 + (x_2 - 3)^2 + e^{x_1^2 + x_2^2}');

%% Paso 1: Inicializar el algoritmo

% Punto inicial x0
x0 = [0; 0];  % Iniciamos en el origen [x1, x2]

% Parámetros del algoritmo
delta = 1e-6;         % Tolerancia para la convergencia
max_iter = 100;       % Número máximo de iteraciones
iter = 0;

% Inicializar errores
error_1 = delta + 1;  % Error ||x_{k+1} - x_k||
error_2 = delta + 1;  % Error ||grad_f(x_{k+1})||
x_k = x0;             % Iniciar en x0
x_hist = x_k';        % Guardar la historia de iteraciones para graficar

% Inicializar tabla para guardar los resultados por iteración
tabla_iteraciones = [];

%% Implementación del Método del Gradiente Descendente con Búsqueda Dicotómica

while (error_1 > delta || error_2 > delta) && iter < max_iter
    iter = iter + 1;
    
    %% Paso 2: Calcular el gradiente en el punto actual y la tasa de aprendizaje usando búsqueda dicotómica
    gradiente = grad_f(x_k);  
    ft = @(t) f(x_k - t * gradiente);  % Definir la función unidimensional en la dirección del gradiente   
    t_k = busqueda_dicotomica(ft, 0, 0.1, delta);  % Búsqueda dicotómica para encontrar el mejor t_k (learning rate)
                                                   % Intervalo inicial [0, 0.1]; probar con b=0.07
    
    %% Paso 3: Actualizar el punto usando el gradiente descendente
    x_k_plus_1 = x_k - t_k * gradiente;
    
    %% Calcular los errores
    error_1 = norm(x_k_plus_1 - x_k);  % Diferencia entre puntos sucesivos
    error_2 = norm(grad_f(x_k_plus_1));  % Tamaño del gradiente
    
    %% Guardar resultados en cada iteración en la tabla
    tabla_iteraciones = [tabla_iteraciones; iter, x_k(1), x_k(2), f(x_k), t_k, error_1, error_2];
    
    % Actualizar x_k y guardar el historial
    x_k = x_k_plus_1;
    x_hist = [x_hist; x_k'];  % Guardar el nuevo punto en el historial
end

%% Paso 4: Imprimir resultados

% Mostrar la tabla con las iteraciones
T = array2table(tabla_iteraciones, 'VariableNames', {'Iteración', 'x_1', 'x_2', 'f(x_1, x_2)', 't_k', 'Error_1', 'Error_2'});
disp(T);

% Mostrar la solución
x_opt = x_k; 
fval = f(x_opt);
fprintf('Solución óptima encontrada en la iteración %d:\n', iter);
disp(['x_1 = ', num2str(x_opt(1))]);
disp(['x_2 = ', num2str(x_opt(2))]);
disp(['Valor mínimo de f(x_1, x_2) = ', num2str(fval)]);

function t_opt = busqueda_dicotomica(f, a, b, delta) 
    %% Función auxiliar: Búsqueda Dicotómica
    epsilon = delta / 10;  % Distancia entre los puntos (epsilon < delta)
    while (b - a) > delta
        x1 = (a + b) / 2 - epsilon / 2;
        x2 = (a + b) / 2 + epsilon / 2;
        if f(x1) < f(x2)
            b = x2;
        else
            a = x1;
        end
    end
    t_opt = (a + b) / 2;
end
