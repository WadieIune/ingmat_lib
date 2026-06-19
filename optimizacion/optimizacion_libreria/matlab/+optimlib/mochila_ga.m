function [mejor,mejorValor,info] = mochila_ga(valores,pesos,capacidad,N,Gmax,pm)
%MOCHILA_GA Algoritmo genetico para mochila 0-1.
if nargin < 4 || isempty(N), N = 40; end
if nargin < 5 || isempty(Gmax), Gmax = 100; end
if nargin < 6 || isempty(pm), pm = 1/numel(valores); end
valores = valores(:)'; pesos = pesos(:)';
fitness = @(bits) sum(bits.*valores) - max(0,sum(bits.*pesos)-capacidad)*1000;
[mejor,mejorValor,info] = optimlib.ga_binario(fitness,numel(valores),N,Gmax,pm,true);
info.peso = sum(mejor.*pesos); info.capacidad = capacidad;
end
