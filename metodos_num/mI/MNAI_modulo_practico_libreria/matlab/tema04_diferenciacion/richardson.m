function R = richardson(aprox, h, niveles, orden_base, tipo_error)
%RICHARDSON Tabla de extrapolacion de Richardson.
%   aprox es una funcion anonima que recibe h y devuelve N1(h).
%   tipo_error: 'todos' para potencias consecutivas, 'pares' para potencias pares.

if nargin < 5
    tipo_error = 'todos';
end
R = zeros(niveles, niveles);
for i = 1:niveles
    R(i,1) = aprox(h/2^(i-1));
end
for j = 2:niveles
    for i = j:niveles
        if strcmpi(tipo_error,'pares')
            q = orden_base + 2*(j-2);
        else
            q = orden_base + (j-2);
        end
        R(i,j) = R(i,j-1) + (R(i,j-1)-R(i-1,j-1))/(2^q - 1);
    end
end
end
