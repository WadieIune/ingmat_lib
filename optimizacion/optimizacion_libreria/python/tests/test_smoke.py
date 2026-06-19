import numpy as np
from optimlib import (
    derivative, fibonacci_search, newton_1d, simplex, held_karp_tsp,
    tsp_bruteforce, pso, penalty_method
)


def test_derivative():
    assert abs(derivative(lambda x: x*x, 3.0) - 6.0) < 1e-4


def test_fibonacci():
    res = fibonacci_search(lambda x: (x-2)**2, 0, 5, tol=1e-5)
    assert abs(res.x - 2) < 1e-3


def test_newton_1d():
    res = newton_1d(lambda x: 2*(x-2), lambda x: 2, 0)
    assert abs(res.x - 2) < 1e-8


def test_simplex():
    c = np.array([50, 40])
    A = np.array([[4, 3], [2, 3]])
    b = np.array([240, 180])
    res = simplex(c, A, b, maximize=True)
    assert res.success
    assert abs(res.fun - 3100) < 1e-6


def test_tsp():
    D = np.array([[0,10,15,20], [10,0,35,25], [15,35,0,30], [20,25,30,0]], dtype=float)
    assert held_karp_tsp(D).fun == tsp_bruteforce(D).fun


def test_penalty():
    f = lambda x: x[0]**2 + x[1]**2
    h = lambda x: x[0] + x[1] - 1
    res = penalty_method(f, [5, 5], eq_constraints=[h], max_outer=6)
    assert abs(sum(res.x) - 1) < 1e-3
