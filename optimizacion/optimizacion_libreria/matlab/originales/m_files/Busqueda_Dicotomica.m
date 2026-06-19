%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%                 ALGORITMO PARA LA BUSQUEDA DICOTÓMICA                 %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% PROF. ANDRÉS PÉREZ %%
%%       PROBLEMA: Encontrar el valor extremo de una función f(x)        %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Consideraciones iniciales %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear all
clc
tic                                         % Inicio de contador de tiempo
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% FUNCIÓN DE PRUEBA 1
f=inline('x^4-0.25')                        % Función Unimodal
%% Región de Incertidumbre 1 - Parámetros de Entrada %%%%%%%%%%%%%%%%%%%%%%
ak=-0.5;                                    % Límite Inferior del Intervalo
bk=1;                                       % Límite Inferior del Intervalo
eps=0.01;                                  % Valor del epsilon
delta=0.11;                                 % Tolerancia del Método
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% FUNCIÓN DE PRUEBA 2
%f=inline('x^2+2*x')                        % Función Unimodal
%% Región de Incertidumbre 2 - Parámetros de Entrada %%%%%%%%%%%%%%%%%%%%%%
%ak=-3;                                     % Límite Inferior del Intervalo      
%bk=5;                                      % Límite Superior del Intervalo
%eps=0.001                                  % Valor del epsilon
%delta=0.01                                 % Tolerancia del Método
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%                         INICIO DEL ALGORITMO                          %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
xm=(ak+bk)/2;                               % Punto Medio del Intervalo
%% Actualización de la Región de Incertidumbre %%%%%%%%%%%%%%%%%%%%%%%%%%%%
xak=xm-eps/2;                                 % Límite Inferior k-ésimo
xbk=xm+eps/2;                                 % Límite Superior k-ésimo
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%              EVALUACIONES PARA POSIBILIDADES DE BOLZANO               %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fl=f(xak);                                  % Altura en extremo izquierdo
fr=f(xbk);                                  % Altura en extremo derecho
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%                     INICIO DEL PROCESO ITERATIVO                      %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
iter=0;                             % Inicializamos el contador
%% Grafica Inicial %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)                            
plot(xak,fl,'*b',xbk,fr,'*r')       % Gráfica de primeras evaluaciones
hold on;                             

while abs(bk-ak)>= delta            % Criterio de Parada (m(Ik)=abs(bk-ak))

    iter=iter+1;                    % Actualización del Contador

    if fl>fr                        % Verifica que f(ak)>f(bk)
       ak=xak;                      % Actualización de límite izquierdo
    elseif fl<=fr                    % Verifica que f(ak)<=f(bk)
       bk=xbk                       % Actualización de límite derecho
    end

     xm=(ak+bk)/2                   % Actualización de punto medio
     xak=xm-eps/2;                    % Actualización límite Inferior k-ésimo
     xbk=xm+eps/2;                    % Actualización límite Inferior k-ésimo

     fl=f(xak);                     % Altura en extremo izquierdo
     fr=f(xbk);                     % Altura en extremo izquierdo

    D(iter,:)=[ak xak xbk bk];      % Registro de Intervalos

    %figure(iter+1)
    plot(xak,fl,'*b',xbk,fr,'*r')   % Grafica con todos los iterados
end

D                  % Muestra la matriz con todos los intervalos e iterados
%% GRÁFICA DE FUNCIÓN DE PRUEBA 1
x=-0.5:0.1:1;
y=x.^4-0.25;
ak(end)
bk(end)
mk=bk(end)-ak(end)
res=(ak(end)+bk(end))/2
%% GRÁFICA DE FIUNCIÓN DE PRUEBA 2
%x=-3:0.1:5;
%y=x.^2+2.*x;
toc                                            % Tiempo final de ejecución
plot(x,y)
title('Búsqueda Dicotómica')
hold on
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%








