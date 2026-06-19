function val = diferencias_finitas(f,x,h,derivada,metodo,orden)
%DIFERENCIAS_FINITAS Aproxima derivadas con diferencias finitas.
% val = optimlib.diferencias_finitas(f,x,h,derivada,metodo,orden)
% derivada: 1 o 2. metodo: 'central', 'adelante', 'atras'. orden: 1,2,4.
if nargin < 3 || isempty(h), h = 1e-5; end
if nargin < 4 || isempty(derivada), derivada = 1; end
if nargin < 5 || isempty(metodo), metodo = 'central'; end
if nargin < 6 || isempty(orden), orden = 2; end
if h <= 0, error('h debe ser positivo.'); end
switch lower(metodo)
    case {'forward','adelante'}
        if derivada == 1 && orden == 1
            val = (f(x+h)-f(x))/h;
        elseif derivada == 1 && orden == 2
            val = (-3*f(x)+4*f(x+h)-f(x+2*h))/(2*h);
        elseif derivada == 2 && orden == 2
            val = (2*f(x)-5*f(x+h)+4*f(x+2*h)-f(x+3*h))/(h^2);
        else
            error('Formula no soportada.');
        end
    case {'backward','atras'}
        if derivada == 1 && orden == 1
            val = (f(x)-f(x-h))/h;
        elseif derivada == 1 && orden == 2
            val = (3*f(x)-4*f(x-h)+f(x-2*h))/(2*h);
        elseif derivada == 2 && orden == 2
            val = (2*f(x)-5*f(x-h)+4*f(x-2*h)-f(x-3*h))/(h^2);
        else
            error('Formula no soportada.');
        end
    case {'central','centrada'}
        if derivada == 1 && orden == 2
            val = (f(x+h)-f(x-h))/(2*h);
        elseif derivada == 1 && orden == 4
            val = (-f(x+2*h)+8*f(x+h)-8*f(x-h)+f(x-2*h))/(12*h);
        elseif derivada == 2 && orden == 2
            val = (f(x+h)-2*f(x)+f(x-h))/(h^2);
        elseif derivada == 2 && orden == 4
            val = (-f(x+2*h)+16*f(x+h)-30*f(x)+16*f(x-h)-f(x-2*h))/(12*h^2);
        else
            error('Formula no soportada.');
        end
    otherwise
        error('Metodo no reconocido.');
end
end
