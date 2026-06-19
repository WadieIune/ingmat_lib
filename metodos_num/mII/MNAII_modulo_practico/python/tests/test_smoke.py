import unittest
import numpy as np
from mna2.linear_algebra import crout_tridiagonal
from mna2.bvp import finite_difference_linear_dirichlet
from mna2.pde import heat_explicit_dirichlet
from mna2.fem import fem1d_rayleigh_ritz_linear, fem2d_poisson_dirichlet

class SmokeTests(unittest.TestCase):
    def test_crout(self):
        a = np.array([2.,2.,2.])
        b = np.array([1.,1.])
        c = np.array([1.,1.])
        d = np.ones(3)
        A = np.diag(a)+np.diag(b,1)+np.diag(c,-1)
        x = crout_tridiagonal(a,b,c,d)
        self.assertLess(np.linalg.norm(A@x-d), 1e-12)

    def test_bvp_linear(self):
        x, y = finite_difference_linear_dirichlet(lambda x: 0*x, lambda x: 0*x, lambda x: 0*x, 0, 1, 0, 1, 10)
        self.assertLess(np.max(np.abs(y-x)), 1e-12)

    def test_heat(self):
        zero = lambda t: np.zeros_like(t, dtype=float)
        U, x, t, lam = heat_explicit_dirichlet(1.0, lambda x: np.sin(np.pi*x), zero, zero, 1.0, 20, 0.01, 200)
        exact = np.exp(-np.pi**2*t[-1])*np.sin(np.pi*x)
        self.assertLess(np.max(np.abs(U[:,-1]-exact)), 2e-3)

    def test_fem1d(self):
        x = np.linspace(0, 1, 21)
        _, u, _, _ = fem1d_rayleigh_ritz_linear(lambda x: 1.0, lambda x: 0.0, lambda x: np.pi**2*np.sin(np.pi*x), x)
        self.assertLess(np.max(np.abs(u - np.sin(np.pi*x))), 3e-3)

    def test_fem2d(self):
        f = lambda x, y: 2*np.pi**2*np.sin(np.pi*x)*np.sin(np.pi*y)
        nodes, tri, u, _, _ = fem2d_poisson_dirichlet(f, lambda x, y: 0.0, 0, 1, 0, 1, 6, 6)
        exact = np.sin(np.pi*nodes[:,0])*np.sin(np.pi*nodes[:,1])
        self.assertLess(np.max(np.abs(u-exact)), 8e-2)

if __name__ == '__main__':
    unittest.main()
