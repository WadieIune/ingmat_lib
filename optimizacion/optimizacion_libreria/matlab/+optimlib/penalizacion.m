function [xopt,fopt,info] = penalizacion(f,restricciones,x0,rho0,beta,tol,maxOuter)
%PENALIZACION Metodo de penalizacion exterior para restricciones h_i(x)=0.
% restricciones debe ser un cell array de funciones anonimas h_i.
if nargin < 4 || isempty(rho0), rho0 = 1; end
if nargin < 5 || isempty(beta), beta = 10; end
if nargin < 6 || isempty(tol), tol = 1e-6; end
if nargin < 7 || isempty(maxOuter), maxOuter = 10; end
x = x0(:); rho = rho0; hist = zeros(maxOuter,numel(x)+3);
for k=1:maxOuter
    F = @(z) f(z) + rho*penalty_value(z,restricciones);
    gradF = @(z) optimlib.gradiente_numerico(F,z);
    [x,~,inner] = optimlib.gradiente_descendente(F,gradF,x,tol*0.1,200,'armijo');
    viol = sqrt(penalty_value(x,restricciones));
    hist(k,:) = [k x' rho viol];
    if viol < tol, break; end
    rho = beta*rho;
end
xopt = x; fopt = f(xopt);
info.iter = k; info.rho = rho; info.violacion = viol; info.historial = hist(1:k,:);
end

function p = penalty_value(x,restricciones)
p = 0;
for i=1:numel(restricciones)
    p = p + restricciones{i}(x)^2;
end
end
