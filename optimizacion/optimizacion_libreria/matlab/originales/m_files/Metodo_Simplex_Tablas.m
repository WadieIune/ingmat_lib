%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%            MÉTODO SIMPLEX PARA PROBLEMA DE DOS VARIABLES             %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%   PROF. Andrés Pérez %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear all
clc
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% NOTA: Para pasar a un problema de más dimensiones, basta con agregar %%
%%       las variables necesarias a cada componente.                    %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%                DECLARACIÓN DE COMPONENTES DE ENTRADA                 %%

%C=[-300 -400]                   % Vector de Costes. Se inicia en negativo 
                                 % para que entre al bucle
%B=[120; 180]                     % Vector de Recursos
%A=[3 3;3 6]                     % Matriz de Restricciones

%C=[-50 -80]                   % Vector de Costes. Se inicia en negativo 
                                 % para que entre al bucle
%B=[120; 90]                     % Vector de Recursos
%A=[1 2;1 1]                     % Matriz de Restricciones

C=[1 -2]                   % Vector de Costes. Se inicia en negativo 
                                 % para que entre al bucle
B=[2; 6]                     % Vector de Recursos
A=[-1 1;-1 2]                     % Matriz de Restricciones
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%                        PARÁMETROS DE INICIO                          %%
nr=size(A,1);                                 % nr=Número de Restricciones 
Xsol=[A eye(nr) B;C zeros(1,nr) 0]            % Matriz con datos ordenados

fin=Xsol(end,1:end-1)<0;
    %if fin==0
      %  break
   % end
    
[a,c]=min(Xsol(end,:));                                  % Columna Pivote
Variable_Entrada_1=Xsol(:,c)             % Variable que entra a la base
Variable_Salida_1=Xsol(c,:)               % Variable que sale de la base
Xre=Xsol(:,end)./Xsol(:,c);        % Divide término a término los recursos 
                                  % con la columna pivote
i=Xre<=0;                   % Encuentra negativos o ceros en los recursos 
d=Xre;                                         % Guarda los recursos en d

d(i)=inf;                    % Donde es cero o negativo, pone un infinito
[b,f]=min(d);          % Encuentra el menor positivo en la columna pivote

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Proceso Gaussiano %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Xsol(f,1:end)=Xsol(f,1:end)/Xsol(f,c);    % Divide a la fila pivote por el 
                                          % elemento pivote f_p/e_p
%% Entramos al bucle gaussiano para colocar ceros y unos arriba y abajo
for i=1:1:size(Xsol,1)                                     % Hace el Gauss
    if i~=f                        % No realiza el Gauss en la fila pivote
       Xsol(i,:)=Xsol(i,:)-(Xsol(i,c)*Xsol(f,:)); % La forma es:
% Nueva_ecuac=Anterior_ecuac-(Coef.Columna entrante) x (Nueva_ecuac_pivote)
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Tablas Simplex %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% TABLA 1 - PRIMERA ITERACIÓN %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Tabla_Iteracion_1=Xsol                                 % Primera Iteración

fin=Tabla_Iteracion_1(end,1:end-1)<0;
    %if fin==0
       % break
   % end
[a,c]=min(Tabla_Iteracion_1(end,:)); % Columna pivote
Variable_Entrada_2=Xsol(:,c) % Variable de entrada
Variable_Salida_2=Xsol(c,:) % Variable de Salida
Xre=Tabla_Iteracion_1(:,end)./Tabla_Iteracion_1(:,c);
i=Xre<=0; % Encuentra negativos o ceros en los recursos
d=Xre;
d(i)=inf; %Donde es cero o negativo pone infinito
[b,f]=min(d); % Encuentra en la columna pivote el positivo más pequeño
Tabla_Iteracion_1(f,1:end)=Tabla_Iteracion_1(f,1:end)/Tabla_Iteracion_1(f,c);

for i=1:1:size(Tabla_Iteracion_1,1) % Hace el Gauss
    if i~=f % No realiza Gauss en la fila pivote
        Tabla_Iteracion_1(i,:)=Tabla_Iteracion_1(i,:)-(Tabla_Iteracion_1(i,c)*Tabla_Iteracion_1(f,:))
    end
end

%Tabla_Iteracion_2=Tabla_Iteracion_1  % Tabla de Iteración 2

Xsol









