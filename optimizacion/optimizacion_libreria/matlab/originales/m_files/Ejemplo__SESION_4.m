%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Método Simplex - ToolBox de Matlab
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% 1. Definición de variables:
x = optimvar('x','LowerBound',0);  % x es real mayor o igual a 0
y = optimvar('y','LowerBound',0);  % y es real mayor o igual a 0


%% Planteamiento del Problema de optimización:
Optima_Finita = optimproblem; 
%% Nota: La sentencia 'optimproblem' define un problema de optimización

%% Función objetivo:
Optima_Finita.Objective = 1*x+2*y;
%% Nota: Esto extrae la función objetivo desde el 'optimproblem'

%% Restricciones:
Optima_Finita.Constraints.cons1 =  1*x + 3*y <= 18;
Optima_Finita.Constraints.cons2 =  1*x + 1*y <= 8;
Optima_Finita.Constraints.cons3 = 2*x + 1*y <=  14;

%% Nota: Definición dentro del problema de optimización de las restricciones

%% Definición de la optimización
%% prob.ObjectiveSense = 'maximize' or 'minimize';
%% Nota: El objetivo es maximizar la función objetivo:
Optima_Finita.ObjectiveSense = 'maximize';
%%%---%%%
%% Resolvemos el problema:
[sol,fval] = solve(Optima_Finita);
%% 'solve' utiliza el linprog del método simplex para resolver el problema
%% Nota: 'sol' contiene la solución del problema:

%% Output: Salida de la solución
fprintf('La solución del problema es: x= %f, y= %f.',sol.x,sol.y);
%% Nota: fval contine el valor de la función objetivo (F.O.) en el óptimo
fprintf('El valor de la F.O. en el óptimo es %f.',fval);