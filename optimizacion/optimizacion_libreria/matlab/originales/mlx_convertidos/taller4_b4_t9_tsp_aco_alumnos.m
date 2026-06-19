%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% ALGORITMO DE OPTIMIZACIÓN POR COLONIA DE HORMIGAS (ACO) PARA TSP
% Basado y mejorado a partir del script de caminos Hamiltonianos visto en
% clases.
%
% Se construye la matriz de distancias usando las aristas definidas.
% Luego se aplica ACO con parámetros configurables para buscar la ruta 
% hamiltoniana (ciclo) de menor longitud.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clc; clear; close all;

disp('===== ALGORITMO DE OPTIMIZACIÓN POR COLONIA DE HORMIGAS (ACO) PARA TSP =====');

%% PARÁMETROS DEL PROBLEMA

n_ciudades = 5;  % Número total de ciudades
ciudades = {'C1','C2','C3','C4','C5'};  % Nombres de las ciudades

% Matriz de distancias simétrica entre ciudades (grafo completo)
distMatrix = [ 0 10 15 20 25;
              10  0 35 25 30;
              15 35  0 30 20;
              20 25 30  0 18;
              25 30 20 18  0];

%% PARÁMETROS DE LA COLONIA DE HORMIGAS
numHormigas    = 2;     % Número de hormigas
maxIteraciones = 5;    % Número máximo de iteraciones
alpha          = 0.5;   % Importancia de las feromonas
beta           = 0.5;   % Importancia de la heurística (1/distancia)
rho            = 0.5;   % Tasa de evaporación de las feromonas
Q              = 1;     % Constante de depósito de feromonas (para global update)

% Semilla aleatoria para reproducibilidad (opcional)
rng('default');

%% INICIALIZACIÓN DE FEROMONAS
% Tau(i,j) es la feromona en la arista (i,j).
% Inicialmente, un valor pequeño constante en todas las aristas (p.ej. 1/(numNodos^2))
tau = ones(n_ciudades, n_ciudades) * (1 / (n_ciudades^2));

% Matriz heurística (eta), donde eta(i,j) = 1/distMatrix(i,j) si hay conexión
eta = 1 ./ distMatrix;
eta(isinf(eta)) = 0;  % Donde no hay conexión, 0

%% ESTRUCTURAS PARA GUARDAR LA MEJOR SOLUCIÓN
mejorCosto   = inf;      % El costo (longitud) más bajo encontrado
mejorRecorrido = [];     % La mejor ruta encontrada (ciclo hamiltoniano)

% Para registrar la evolución del costo a lo largo de las iteraciones
costoIter = zeros(maxIteraciones,1);

%% BUCLE PRINCIPAL DE ACO
for iter = 1:maxIteraciones
    
    % Cada hormiga construirá una ruta TSP completa de numNodos nodos
    % (asumiendo que regresa al nodo inicial para cerrar el ciclo).
    rutas      = zeros(numHormigas, n_ciudades+1);  % +1 para volver al inicio
    distancias = zeros(numHormigas, 1);
    
    for h = 1:numHormigas
        
        % Escogemos aleatoriamente un nodo inicial (puedes fijarlo a 1 si gustas)
        % nodoInicio = randi(numNodos);
        nodoInicio = 1;
        
        % Ruta de la hormiga h
        rutaHormiga = zeros(1,n_ciudades+1);
        rutaHormiga(1) = nodoInicio;
        
        % Nodos no visitados
        visitados = false(1,n_ciudades);
        visitados(nodoInicio) = true;
        
        % Construir la ruta
        for paso = 2:n_ciudades
            nodoActual = rutaHormiga(paso-1);
            
            % Calcular las probabilidades de transición
            % Solo consideramos los nodos NO visitados
            probs = zeros(1,n_ciudades);
            for j = 1:n_ciudades
                if ~visitados(j) && distMatrix(nodoActual,j) < inf
                    % Probabilidad proporcional a [tau(i,j)]^alpha * [eta(i,j)]^beta
                    probs(j) = (tau(nodoActual,j)^alpha) * (eta(nodoActual,j)^beta);
                end
            end
            
            % Normalización para convertir a distribución de probabilidad
            sumProbs = sum(probs);
            if sumProbs == 0
                % Significa que la hormiga está atrapada (no hay arista hacia algún nodo no visitado).
                % Esto puede pasar en grafos no completamente conectados.
                % Salimos y penalizamos con distancia infinita.
                distancias(h) = inf;
                break;
            else
                probs = probs / sumProbs;
            end
            
            % Ruleta para elegir el siguiente nodo
            r = rand;
            cumulative = cumsum(probs);
            siguiente = find(r <= cumulative, 1, 'first');
            
            % Añadimos siguiente nodo a la ruta
            rutaHormiga(paso) = siguiente;
            visitados(siguiente) = true;
        end
        
        % Cerramos el ciclo, volviendo al nodoInicio
        rutaHormiga(end) = nodoInicio;
        
        % Si la hormiga no quedó atrapada, calculamos la distancia total
        if distancias(h) < inf
            distTotal = 0;
            for paso = 1:n_ciudades
                distTotal = distTotal + distMatrix(rutaHormiga(paso), rutaHormiga(paso+1));
            end
            distancias(h) = distTotal;
        end
        
        % Guardamos la ruta
        rutas(h,:) = rutaHormiga;
    end
    
    % Actualizamos la mejor solución encontrada en esta iteración
    [minDist, idxMin] = min(distancias);
    if minDist < mejorCosto
        mejorCosto     = minDist;
        mejorRecorrido = rutas(idxMin,:);
    end
    
    % Almacena para ver la evolución
    costoIter(iter) = mejorCosto;
    
    %% ACTUALIZACIÓN GLOBAL DE FEROMONAS
    % Evaporación
    tau = (1 - rho) * tau;
    
    % Depósito de feromonas en las rutas de cada hormiga
    for h = 1:numHormigas
        if isinf(distancias(h))
            continue;  % No actualizar si la hormiga quedó atrapada (ruta inválida)
        end
        % Cantidad de feromona a depositar
        deltaTau = Q / distancias(h);
        for paso = 1:n_ciudades
            i = rutas(h, paso);
            j = rutas(h, paso+1);
            tau(i,j) = tau(i,j) + deltaTau;
            tau(j,i) = tau(j,i) + deltaTau;  % si es no dirigido
        end
    end
    
    % Mostrar avance
    fprintf('Iteración %d/%d - Mejor Costo: %.4f\n', iter, maxIteraciones, mejorCosto); 
end

%% RESULTADOS FINALES
disp(' ');
disp('===== RESULTADOS =====');
disp(['Mejor ruta encontrada: ', num2str(mejorRecorrido)]);
disp(['Mejor costo (distancia total): ', num2str(mejorCosto)]);

% Graficamos la evolución del mejor costo por iteración:
figure;
plot(1:maxIteraciones, costoIter, 'r-o','LineWidth',1.2);
xlabel('Iteración'); ylabel('Costo (Distancia)'); grid on;
title('Evolución del mejor costo - ACO para TSP');
