% Limpieza de la consola, variables y figuras
clc; clear; close all;

% Definimos la matriz de adyacencia (distancias entre ciudades)
A = [ 0 10 15 20 25;
     10  0 35 25 30;
     15 35  0 30 20;
     20 25 30  0 18;
     25 30 20 18  0];

n = size(A, 1);  % Número de ciudades
labels = {'C1','C2','C3','C4','C5'};  % Etiquetas

% Fijamos la ciudad inicial (C1) y generamos las permutaciones
ciudades = 2:n;           % De C2 a C5  
rutas = perms(ciudades);  % (n-1)! permutaciones

mejorCosto = inf;
mejorCamino = [];

% Evaluamos todas las rutas posibles
for i = 1:size(rutas, 1)
    ruta = [1, rutas(i,:), 1];  % Ruta completa (inicio y fin en C1)
    costo = sum(arrayfun(@(j) A(ruta(j), ruta(j+1)), 1:n));
    
    if costo < mejorCosto
        mejorCosto = costo;
        mejorCamino = ruta;
    end
end

% Mostrar resultado
fprintf('Ruta óptima (Fuerza Bruta):\n');
fprintf('%s', labels{mejorCamino(1)});
for i = 2:length(mejorCamino)
    fprintf('→ %s ', labels{mejorCamino(i)});
end
fprintf('\nCosto total: %d\n', mejorCosto);
