import math
import numpy as np

from mna1.interpolation import divided_differences, newton_eval, natural_cubic_spline
from mna1.integration import simpson, integrate_gauss_legendre, integrate_gauss_laguerre, integrate_gauss_hermite
from mna1.pvi import rk4
from mna1.linear_systems import jacobi, gauss_seidel
from mna1.nonlinear import newton
from mna1.nonlinear_systems import newton_system


def test_interpolation_newton():
    x = np.array([0.0, 1.0, 2.0])
    y = x**2
    c, _ = divided_differences(x, y)
    assert abs(newton_eval(c, x, 1.5) - 2.25) < 1e-12


def test_spline_interpolates_nodes():
    x = np.linspace(0, 1, 5)
    y = np.sin(x)
    S = natural_cubic_spline(x, y)
    assert np.max(np.abs(S(x) - y)) < 1e-12


def test_integration():
    val = simpson(lambda x: np.sin(x), 0, math.pi, 100)
    assert abs(val - 2.0) < 1e-7
    val2 = integrate_gauss_legendre(lambda x: x**4, -1, 1, 3)
    assert abs(val2 - 2/5) < 1e-14
    val3 = integrate_gauss_laguerre(lambda x: x, 4)  # int exp(-x) x dx = 1
    assert abs(val3 - 1.0) < 1e-12
    val4 = integrate_gauss_hermite(lambda x: x**2, 5)  # sqrt(pi)/2
    assert abs(val4 - math.sqrt(math.pi)/2) < 1e-12


def test_pvi_rk4():
    f = lambda t, y: y
    t, y = rk4(f, 0, 1, 1, 20)
    assert abs(y[-1] - math.e) < 1e-6


def test_linear_systems():
    A = np.array([[10, -1, 2, 0], [-1, 11, -1, 3], [2, -1, 10, -1], [0, 3, -1, 8]], dtype=float)
    b = np.array([6, 25, -11, 15], dtype=float)
    rj = jacobi(A, b, np.zeros(4), tol=1e-8, maxiter=200)
    rg = gauss_seidel(A, b, np.zeros(4), tol=1e-8, maxiter=200)
    exact = np.linalg.solve(A, b)
    assert np.linalg.norm(rj.x - exact, ord=np.inf) < 1e-6
    assert np.linalg.norm(rg.x - exact, ord=np.inf) < 1e-8


def test_nonlinear_scalar():
    r = newton(lambda x: math.cos(x)-x, lambda x: -math.sin(x)-1, 1.0, tol=1e-12)
    assert abs(r.root - 0.7390851332151607) < 1e-12


def test_nonlinear_system():
    def F(X):
        x, y = X
        Fx = np.array([math.exp(x)*math.exp(y) + x*math.cos(y), x + y - 1])
        J = np.array([[math.exp(x)*math.exp(y) + math.cos(y), math.exp(x)*math.exp(y) - x*math.sin(y)], [1, 1]])
        return Fx, J
    r = newton_system(F, np.array([2.0, -1.0]), tol=1e-12)
    assert np.linalg.norm(F(r.root)[0]) < 1e-10


if __name__ == "__main__":
    test_interpolation_newton()
    test_spline_interpolates_nodes()
    test_integration()
    test_pvi_rk4()
    test_linear_systems()
    test_nonlinear_scalar()
    test_nonlinear_system()
    print("All smoke tests passed")
