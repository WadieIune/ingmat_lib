function val = derivada_finita(f, x, h, derivada, esquema, orden)
%DERIVADA_FINITA Aproxima derivadas con formulas de diferencias finitas.
%   val = derivada_finita(f,x,h,derivada,esquema,orden)
%   derivada: 1, 2 o 3
%   esquema: 'progresiva', 'regresiva' o 'central'
%   orden: orden teorico del error disponible para ese esquema.

esquema = lower(esquema);
if derivada == 1
    if strcmp(esquema,'progresiva') && orden == 1
        val = (f(x+h)-f(x))/h;
    elseif strcmp(esquema,'regresiva') && orden == 1
        val = (f(x)-f(x-h))/h;
    elseif strcmp(esquema,'central') && orden == 2
        val = (f(x+h)-f(x-h))/(2*h);
    elseif strcmp(esquema,'progresiva') && orden == 2
        val = (-f(x+2*h)+4*f(x+h)-3*f(x))/(2*h);
    elseif strcmp(esquema,'regresiva') && orden == 2
        val = (3*f(x)-4*f(x-h)+f(x-2*h))/(2*h);
    elseif strcmp(esquema,'central') && orden == 4
        val = (-f(x+2*h)+8*f(x+h)-8*f(x-h)+f(x-2*h))/(12*h);
    else
        error('Combinacion no implementada para primera derivada.');
    end
elseif derivada == 2
    if strcmp(esquema,'progresiva') && orden == 1
        val = (f(x+2*h)-2*f(x+h)+f(x))/(h^2);
    elseif strcmp(esquema,'regresiva') && orden == 1
        val = (f(x)-2*f(x-h)+f(x-2*h))/(h^2);
    elseif strcmp(esquema,'central') && orden == 2
        val = (f(x+h)-2*f(x)+f(x-h))/(h^2);
    elseif strcmp(esquema,'progresiva') && orden == 2
        val = (-f(x+3*h)+4*f(x+2*h)-5*f(x+h)+2*f(x))/(h^2);
    elseif strcmp(esquema,'regresiva') && orden == 2
        val = (2*f(x)-5*f(x-h)+4*f(x-2*h)-f(x-3*h))/(h^2);
    elseif strcmp(esquema,'central') && orden == 4
        val = (-f(x+2*h)+16*f(x+h)-30*f(x)+16*f(x-h)-f(x-2*h))/(12*h^2);
    else
        error('Combinacion no implementada para segunda derivada.');
    end
elseif derivada == 3
    if strcmp(esquema,'progresiva') && orden == 1
        val = (f(x+3*h)-3*f(x+2*h)+3*f(x+h)-f(x))/(h^3);
    elseif strcmp(esquema,'regresiva') && orden == 1
        val = (f(x)-3*f(x-h)+3*f(x-2*h)-f(x-3*h))/(h^3);
    elseif strcmp(esquema,'central') && orden == 2
        val = (f(x+2*h)-2*f(x+h)+2*f(x-h)-f(x-2*h))/(2*h^3);
    elseif strcmp(esquema,'central') && orden == 4
        val = (-f(x+3*h)+8*f(x+2*h)-13*f(x+h)+13*f(x-h)-8*f(x-2*h)+f(x-3*h))/(8*h^3);
    else
        error('Combinacion no implementada para tercera derivada.');
    end
else
    error('derivada debe ser 1, 2 o 3.');
end
end
