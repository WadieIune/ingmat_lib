import numpy as np
from mna1.interpolation import (
    divided_differences, newton_eval, lagrange_eval, hermite_eval,
    natural_cubic_spline, clamped_cubic_spline,
)


def f(x):
    return 1/(1 + 25*x*x)


def df(x):
    return -50*x/(1 + 25*x*x)**2


x = np.linspace(-1, 1, 9)
y = f(x)
dy = df(x)
xq = np.linspace(-1, 1, 200)
coef, _ = divided_differences(x, y)
y_newton = newton_eval(coef, x, xq)
y_lagrange = lagrange_eval(x, y, xq)
y_hermite, *_ = hermite_eval(x, y, dy, xq)
S_nat = natural_cubic_spline(x, y)
S_clamp = clamped_cubic_spline(x, y, dy[0], dy[-1])
print("max |Newton-Lagrange| =", np.max(np.abs(y_newton - y_lagrange)))
print("Hermite[100] =", y_hermite[100])
print("Spline natural[100] =", S_nat(xq)[100])
print("Spline sujeto[100] =", S_clamp(xq)[100])
