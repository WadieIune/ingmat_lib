function [xopt,zopt,info] = linprog_solver(c,A,b,Aeq,beq,lb,ub,maximizar)
%LINPROG_SOLVER Wrapper docente de linprog.
if nargin < 4, Aeq = []; beq = []; end
if nargin < 6 || isempty(lb), lb = zeros(numel(c),1); end
if nargin < 7, ub = []; end
if nargin < 8 || isempty(maximizar), maximizar = false; end
cc = c(:); if maximizar, cc = -cc; end
[xopt,fval,exitflag,output] = linprog(cc,A,b,Aeq,beq,lb,ub);
zopt = c(:)'*xopt;
info.fval_linprog = fval; info.exitflag = exitflag; info.output = output;
end
