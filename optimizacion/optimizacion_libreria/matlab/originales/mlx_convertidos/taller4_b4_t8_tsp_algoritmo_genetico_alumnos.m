% Limpieza de la consola, variables y figuras
clc; clear; close all;

% ------------------------
% DATOS DEL PROBLEMA
% ------------------------

n_ciudades = 5;  % Número total de ciudades
ciudades = {'C1','C2','C3','C4','C5'};  % Nombres de las ciudades

% Matriz de distancias simétrica entre ciudades (grafo completo)
D = [ 0 10 15 20 25;
     10  0 35 25 30;
     15 35  0 30 20;
     20 25 30  0 18;
     25 30 20 18  0];

% ------------------------
% PARÁMETROS DEL ALGORITMO GENÉTICO
% ------------------------

N = 6;       % Tamaño de la población
Gmax = 10;   % Número de generaciones (iteraciones del algoritmo genético)
pm = 0.2;    % Probabilidad de mutación por individuo

% ------------------------
% INICIALIZACIÓN DE LA POBLACIÓN
% ------------------------

% Cada cromosoma es una permutación de las ciudades, comenzando siempre en C1
poblacion = zeros(N, n_ciudades);
for i = 1:N
    poblacion(i,:) = [1 randperm(n_ciudades-1)+1];  % C1 siempre como primer nodo
end

% ------------------------
% EVALUACIÓN Y EVOLUCIÓN
% ------------------------

% Función de evaluación: calcula la distancia total de la ruta
distancia_ruta = @(ruta) sum(arrayfun(@(i) D(ruta(i), ruta(i+1)), 1:n_ciudades-1)) + D(ruta(end), ruta(1));

% Inicialización de historial del mejor valor y mejor ruta por generación
hist_best = zeros(Gmax,1);
mejores_rutas = zeros(Gmax,n_ciudades);

for g = 1:Gmax
    % Evaluar cada individuo de la población
    valores = zeros(N,1);
    for i = 1:N
        valores(i) = distancia_ruta(poblacion(i,:));
    end
    
    % Guardar el mejor individuo de la generación actual
    [hist_best(g), idx_best] = min(valores);
    mejores_rutas(g,:) = poblacion(idx_best,:);

    % ------------------------
    % SELECCIÓN
    % ------------------------

    % Selección elitista: se conservan los 2 mejores individuos directamente
    [~, idx] = sort(valores);
    elite = poblacion(idx(1:2), :);

    % Selección por torneo para el resto de padres
    padres = [];
    for i = 1:N-2
        k = randperm(N,2);
        if valores(k(2)) < valores(k(1))
            mejor = k(2);
        else
            mejor = k(1);
        end
        padres = [padres; poblacion(mejor,:)];
    end

    % ------------------------
    % CRUCE CÍCLICO (CX)
    % ------------------------

    % Generar hijos mediante cruce cíclico entre pares de padres
    hijos = [];
    for i = 1:2:size(padres,1)-1
        [h1, h2] = CyclicCrossoverCX(padres(i,:), padres(i+1,:));
        hijos = [hijos; h1; h2];
    end
    hijos = hijos(1:N-2,:);  % Asegurar el número exacto de hijos

    % ------------------------
    % MUTACIÓN POR INTERCAMBIO
    % ------------------------

    for i = 1:size(hijos,1)
        if rand < pm
            idx = randperm(n_ciudades-1,2)+1;  % Elegir dos posiciones (no incluye C1)
            tmp = hijos(i,idx(1));
            hijos(i,idx(1)) = hijos(i,idx(2));
            hijos(i,idx(2)) = tmp;
        end
    end

    % Formar nueva población con elitismo + hijos
    poblacion = [elite; hijos];
end

% ------------------------
% RESULTADOS FINALES
% ------------------------

% Extraer mejor ruta encontrada y su distancia total
[mejor_distancia, idx_final] = min(hist_best);
ruta_optima = [mejores_rutas(idx_final,:) mejores_rutas(idx_final,1)];  % Se cierra el ciclo

% Imprimir ruta óptima encontrada
fprintf('Ruta óptima (Algoritmo Genético):\n');
for i = 1:length(ruta_optima)-1
    fprintf('%s → ', ciudades{ruta_optima(i)});
end
fprintf('%s\n', ciudades{ruta_optima(end)});
fprintf('Costo total: %d\n', mejor_distancia);

% ------------------------
% GRÁFICA DE CONVERGENCIA
% ------------------------

figure;
plot(1:Gmax, hist_best, 'LineWidth', 2);
xlabel('Generación'); ylabel('Mejor distancia');
title('Convergencia del algoritmo genético - TSP');
grid on;

% ------------------------
% FUNCIÓN AUXILIAR: CRUCE CÍCLICO (CX)
% ------------------------

function [h1, h2] = CyclicCrossoverCX(p1, p2)
    %% Comprobaciones básicas
    if numel(p1) ~= numel(p2)
        error('Los padres deben tener la misma longitud.');
    end
    if numel(unique(p1)) ~= numel(p1) || numel(unique(p2)) ~= numel(p2)
        error('Los padres deben ser permutaciones sin repetición.');
    end

    n = numel(p1);
    h1 = nan(1,n);  % Inicializamos con NaN para detectar huecos
    h2 = nan(1,n);

    % 1) Selección aleatoria (o fija) de la posición inicial
    % rng(0); % Semilla fija
    % idxInicio = randi(n);
    idxInicio = 2;

    % 2) Construir el ciclo de índices
    ciclo = false(1,n);
    i = idxInicio;
    while true
        ciclo(i) = true;
        elemento = p2(i);          % Elemento en la misma posición del otro padre
        i = find(p1 == elemento);  % Nueva posición en padre1
        if ciclo(i)                % Si volvemos al inicio, cerramos el ciclo
            break;
        end
    end

    % 3) Copiar genes según el ciclo
    h1        = p1;         % Copia base
    h2        = p2;
    h1(ciclo) = p2(ciclo);  % h1 recibe genes del ciclo de p2
    h2(ciclo) = p1(ciclo);  % h2 recibe genes del ciclo de p1    
end
