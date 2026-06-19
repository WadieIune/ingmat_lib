function [ea, er] = error_absoluto_relativo(valor_exacto, valor_aprox)
%ERROR_ABSOLUTO_RELATIVO Error absoluto y relativo porcentual.
%   [ea, er] = error_absoluto_relativo(valor_exacto, valor_aprox)
%   er se devuelve en tanto por ciento.

ea = abs(valor_exacto - valor_aprox);
if abs(valor_exacto) < eps
    er = NaN;
else
    er = 100 * ea / abs(valor_exacto);
end
end
