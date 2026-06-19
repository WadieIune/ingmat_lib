function [t,Y] = euler_vector(f,a,b,y0,n)
%EULER_VECTOR Euler explicit for systems y'=f(t,y).
h = (b-a)/n;
t = (a:h:b)';
y0 = y0(:);
Y = zeros(n+1,length(y0));
Y(1,:) = y0.';
for k = 1:n
    Y(k+1,:) = (Y(k,:).' + h*f(t(k),Y(k,:).')).';
end
end
