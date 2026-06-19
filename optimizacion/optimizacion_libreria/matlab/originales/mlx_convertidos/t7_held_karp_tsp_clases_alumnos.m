% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definimos la matriz de adyacencia (distancias entre ciudades)
D = [ 0 10 15 20 25;
     10  0 35 25 30;
     15 35  0 30 20;
     20 25 30  0 18;
     25 30 20 18  0];

n = size(D, 1);  % Número de ciudades
Nsub = 2^(n-1);  % Número total de subconjuntos posibles sin incluir C1
labels = {'C1','C2','C3','C4','C5'};  % Etiquetas

% Inicialización de la tabla de costos y rutas
C = inf(n, Nsub);   % Tabla de costos C(i, S+1)
P = cell(n, Nsub);  % Tabla para reconstruir rutas

% Condición base: Costo de ir desde C1 a cada ciudad directamente (S = ∅ ⇒ S = 0 ⇒ columna 1)
for k = 2:n
    C(k, 1) = D(1, k);  % C(v_k, ∅) = d_{1,k}
    P{k, 1} = [1 k];    % Ruta desde C1 a Ck
end

% Programación dinámica: resolución de subproblemas
for S = 1:Nsub-1
    for vk = 2:n
        if bitget(S, vk-1), continue; end  % vk no puede estar en S
        minCost = inf;
        bestPath = [];
        for vj = 2:n
            if ~bitget(S, vj-1), continue; end  % vj debe estar en S
            Sprev = bitset(S, vj-1, 0);         % S \ {vj}
            cost = C(vj, Sprev+1) + D(vj, vk);
            if cost < minCost
                minCost = cost;
                bestPath = [P{vj, Sprev+1} vk];
            end
        end
        if minCost < inf
            C(vk, S+1) = minCost;
            P{vk, S+1} = bestPath;
        end
    end
end

% Cierre del ciclo: calcular el costo total del circuito Hamiltoniano
Sfull = Nsub - 1;  % Conjunto completo: todas las ciudades menos C1
minTotal = inf;
bestPath = [];

for vk = 2:n
    Sprev = bitset(Sfull, vk-1, 0);     % S \ {vk}
    cost = C(vk, Sprev+1) + D(vk,1);    % Costo de ruta + regreso a C1
    if cost < minTotal
        minTotal = cost;
        bestPath = [P{vk, Sprev+1} 1];  % Cerrar el ciclo
    end
end

% Mostrar la ruta óptima
fprintf('Ruta óptima (Held-Karp):\n');
for i = 1:length(bestPath)-1
    fprintf('%s → ', labels{bestPath(i)});
end
fprintf('%s\n', labels{bestPath(end)});
fprintf('Costo total: %d\n', minTotal);
