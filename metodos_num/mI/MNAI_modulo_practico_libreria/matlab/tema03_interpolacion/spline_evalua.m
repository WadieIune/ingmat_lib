function yq = spline_evalua(S, xq)
%SPLINE_EVALUA Evalua un spline cubico construido por esta libreria.

x = S.x(:);
yq = zeros(size(xq));
for k = 1:numel(xq)
    if xq(k) <= x(1)
        i = 1;
    elseif xq(k) >= x(end)
        i = numel(x)-1;
    else
        i = find(x <= xq(k), 1, 'last');
        if i == numel(x), i = i-1; end
    end
    dx = xq(k) - x(i);
    yq(k) = S.a(i) + S.b(i)*dx + S.c(i)*dx^2 + S.d(i)*dx^3;
end
end
