%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%       Algoritmo de Enjambre - Particle Swarm Optimization - PSO      %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Función a Optimizar
f=@(x,y) sin(2*x)+cos(y);
%% Número de Partículas desplegadas
npar =100;
%% Inicializamos particulas y velocidades
x=-pi+ rand ([ npar ,2]) *2* pi;
v =( -2* pi+ rand ([ npar ,2]) *4* pi)*0.1;
%% Inicializamos el óptimo por partícula
xopt =x;
%% Inicializamos el óptimo global
objfunopt =f(x (: ,1) ,x (: ,2) );
[ foptg , ioptg ]= max ( objfunopt );
xoptg =x( ioptg ,:) ;
%% Inicializamos parámetros
c1 =0.1;
c2 =0.2;
%% Inicializamos el Contador de iteraciones
it =0;
while(it <15)
v=v+ c1 * rand (npar ,2) .*( xopt -x) + ...
c2* rand (npar ,2) .* ( xoptg.* ones ( size (x))-x);
x=x+0.2*v;
%% Actualizamos el óptimo encontrado por cada partícula
objfunoptn =f(x (: ,1) ,x (: ,2) );
of_mejorada = objfunoptn > objfunopt ;
xopt ( of_mejorada ,:) =x( of_mejorada ,:) ;
objfunopt ( of_mejorada )= objfunoptn ( of_mejorada );
%% Actualizamos el óptimo global
[ foptg , ioptg ]= max ( objfunopt );
xoptg = xopt ( ioptg ,:) ;
it=it +1;
end
%% Muestra de soluciones óptimas
xoptg
ioptg
foptg
