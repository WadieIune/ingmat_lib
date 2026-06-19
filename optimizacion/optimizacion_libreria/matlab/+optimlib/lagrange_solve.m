function sol = lagrange_solve(f,restricciones,vars)
%LAGRANGE_SOLVE Resuelve condiciones de Lagrange con Symbolic Math Toolbox.
% f: expresion simbolica. restricciones: vector/cell de h_i(x)=0. vars: vector simbolico.
if ~iscell(restricciones), restricciones = num2cell(restricciones); end
m = numel(restricciones); lambda = sym('lambda',[m 1]);
L = f;
for i=1:m, L = L + lambda(i)*restricciones{i}; end
eqs = sym([]);
for i=1:numel(vars), eqs(end+1) = diff(L,vars(i)) == 0; end %#ok<AGROW>
for i=1:m, eqs(end+1) = restricciones{i} == 0; end %#ok<AGROW>
sol = solve(eqs,[vars(:); lambda],'Real',true);
end
