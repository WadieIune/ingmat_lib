function ok = es_diagonal_dominante(A)
%ES_DIAGONAL_DOMINANTE Comprueba dominancia diagonal estricta por filas.

ok = all(abs(diag(A)) > sum(abs(A),2) - abs(diag(A)));
end
