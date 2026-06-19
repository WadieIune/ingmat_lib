function p = acoc(xs)
%ACOC Orden de convergencia computacional aproximado.

xs = xs(:);
if numel(xs) < 4
    p = NaN;
    return;
end
d = abs(diff(xs));
p = log(d(3:end)./d(2:end-1)) ./ log(d(2:end-1)./d(1:end-2));
end
