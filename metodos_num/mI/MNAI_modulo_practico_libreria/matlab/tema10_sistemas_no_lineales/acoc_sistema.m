function p = acoc_sistema(hist)
%ACOC_SISTEMA ACOC para iterados vectoriales almacenados por columnas.

if size(hist,2) < 4
    p = NaN; return;
end
d = zeros(size(hist,2)-1,1);
for k = 1:numel(d)
    d(k) = norm(hist(:,k+1)-hist(:,k));
end
p = log(d(3:end)./d(2:end-1)) ./ log(d(2:end-1)./d(1:end-2));
end
