from __future__ import annotations
import numpy as np


def fem1d_rayleigh_ritz_linear(p, q, f, nodes):
    """Linear FEM/Rayleigh-Ritz for -(p u')' + q u = f, u(a)=u(b)=0."""
    x = np.asarray(nodes, dtype=float).reshape(-1)
    n = x.size
    if n < 3:
        raise ValueError("at least three nodes are required")
    K = np.zeros((n, n), dtype=float)
    F = np.zeros(n, dtype=float)
    gp = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    gw = np.array([5/9, 8/9, 5/9])
    for e in range(n - 1):
        xl, xr = x[e], x[e + 1]
        h = xr - xl
        Ke = np.zeros((2, 2), dtype=float)
        Fe = np.zeros(2, dtype=float)
        for xi_hat, w_hat in zip(gp, gw):
            xi = 0.5*(xl + xr) + 0.5*h*xi_hat
            w = 0.5*h*w_hat
            phi = np.array([(xr - xi)/h, (xi - xl)/h])
            dphi = np.array([-1/h, 1/h])
            Ke += w * (p(xi) * np.outer(dphi, dphi) + q(xi) * np.outer(phi, phi))
            Fe += w * f(xi) * phi
        ind = np.array([e, e + 1])
        K[np.ix_(ind, ind)] += Ke
        F[ind] += Fe
    u = np.zeros(n, dtype=float)
    interior = np.arange(1, n - 1)
    u[interior] = np.linalg.solve(K[np.ix_(interior, interior)], F[interior])
    return x, u, K, F


def rectangular_mesh(a, b, c, d, nx, ny):
    """Rectangle mesh split into two P1 triangles per cell."""
    xs = np.linspace(a, b, nx + 1); ys = np.linspace(c, d, ny + 1)
    nodes = np.array([(x, y) for y in ys for x in xs], dtype=float)
    tri = []
    def idx(i, j):
        return i*(nx + 1) + j
    for i in range(ny):
        for j in range(nx):
            n1 = idx(i, j); n2 = idx(i, j + 1); n3 = idx(i + 1, j); n4 = idx(i + 1, j + 1)
            tri.append([n1, n2, n4])
            tri.append([n1, n4, n3])
    return nodes, np.asarray(tri, dtype=int)


def _local_p1(coords, f):
    x = coords[:, 0]; y = coords[:, 1]
    area = abs(np.linalg.det(np.array([[1, x[0], y[0]], [1, x[1], y[1]], [1, x[2], y[2]]], dtype=float))) / 2
    beta = np.array([y[1]-y[2], y[2]-y[0], y[0]-y[1]])
    gamma = np.array([x[2]-x[1], x[0]-x[2], x[1]-x[0]])
    Ke = (np.outer(beta, beta) + np.outer(gamma, gamma)) / (4*area)
    xc = float(np.mean(x)); yc = float(np.mean(y))
    Fe = f(xc, yc) * area / 3 * np.ones(3)
    return Ke, Fe, area


def fem2d_poisson_dirichlet(f, boundary, a, b, c, d, nx, ny):
    """P1 FEM for -Delta u=f on a rectangle with Dirichlet boundary u=g."""
    nodes, tri = rectangular_mesh(a, b, c, d, nx, ny)
    N = nodes.shape[0]
    K = np.zeros((N, N), dtype=float)
    F = np.zeros(N, dtype=float)
    for element in tri:
        Ke, Fe, _ = _local_p1(nodes[element], f)
        K[np.ix_(element, element)] += Ke
        F[element] += Fe
    tol = 1e-12
    bd = (np.abs(nodes[:, 0]-a) < tol) | (np.abs(nodes[:, 0]-b) < tol) | (np.abs(nodes[:, 1]-c) < tol) | (np.abs(nodes[:, 1]-d) < tol)
    free = np.where(~bd)[0]; bd_idx = np.where(bd)[0]
    u = np.zeros(N, dtype=float)
    u[bd_idx] = np.array([boundary(x, y) for x, y in nodes[bd_idx]])
    Ff = F[free] - K[np.ix_(free, bd_idx)] @ u[bd_idx]
    u[free] = np.linalg.solve(K[np.ix_(free, free)], Ff)
    return nodes, tri, u, K, F
