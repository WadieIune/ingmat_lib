from __future__ import annotations

from typing import Callable, Iterable, Sequence
import numpy as np
from .utils import OptimizationResult
from .finite_differences import gradient as numerical_gradient
from .unconstrained import bfgs, newton_nd


def constraint_violation(x, eq_constraints=(), ineq_constraints=()) -> float:
    """Norma de violacion para h(x)=0 y g(x)<=0."""
    x = np.asarray(x, dtype=float)
    vals = []
    for h in eq_constraints:
        vals.append(float(h(x)))
    for g in ineq_constraints:
        vals.append(max(0.0, float(g(x))))
    if not vals:
        return 0.0
    return float(np.linalg.norm(vals))


def penalty_method(f: Callable[[np.ndarray], float],
                   x0,
                   eq_constraints: Sequence[Callable[[np.ndarray], float]] = (),
                   ineq_constraints: Sequence[Callable[[np.ndarray], float]] = (),
                   rho0: float = 1.0,
                   beta: float = 10.0,
                   tol: float = 1e-6,
                   max_outer: int = 10,
                   max_inner: int = 200) -> OptimizationResult:
    """Metodo de penalizacion exterior.

    Las desigualdades se interpretan como g(x) <= 0.
    """
    x = np.asarray(x0, dtype=float)
    rho = rho0
    history = []
    for k in range(max_outer):
        def F(z, rho=rho):
            pen = 0.0
            for h in eq_constraints:
                pen += float(h(z))**2
            for g in ineq_constraints:
                pen += max(0.0, float(g(z)))**2
            return float(f(z)) + rho * pen
        res = bfgs(F, None, x, tol=tol*0.1, max_iter=max_inner)
        x = np.asarray(res.x, dtype=float)
        viol = constraint_violation(x, eq_constraints, ineq_constraints)
        history.append((x.copy(), float(f(x)), rho, viol, res.nit))
        if viol < tol:
            return OptimizationResult(x=x, fun=float(f(x)), nit=k+1, success=True,
                                      message="Penalizacion convergio", history=history,
                                      extra={"rho": rho, "violation": viol})
        rho *= beta
    viol = constraint_violation(x, eq_constraints, ineq_constraints)
    return OptimizationResult(x=x, fun=float(f(x)), nit=max_outer, success=False,
                              message="Maximo de iteraciones externas", history=history,
                              extra={"rho": rho, "violation": viol})


def augmented_lagrangian_equality(f: Callable[[np.ndarray], float],
                                  h: Callable[[np.ndarray], np.ndarray],
                                  x0, lambda0=None, rho: float = 10.0,
                                  tol: float = 1e-6,
                                  max_outer: int = 20) -> OptimizationResult:
    """Lagrangiano aumentado para restricciones de igualdad h(x)=0."""
    x = np.asarray(x0, dtype=float)
    hx = np.asarray(h(x), dtype=float).reshape(-1)
    lam = np.zeros_like(hx) if lambda0 is None else np.asarray(lambda0, dtype=float).reshape(-1)
    history = []
    for k in range(max_outer):
        def L(z):
            hz = np.asarray(h(z), dtype=float).reshape(-1)
            return float(f(z) + np.dot(lam, hz) + 0.5*rho*np.dot(hz, hz))
        res = bfgs(L, None, x, tol=tol*0.1)
        x = np.asarray(res.x, dtype=float)
        hx = np.asarray(h(x), dtype=float).reshape(-1)
        lam = lam + rho * hx
        history.append((x.copy(), float(f(x)), lam.copy(), np.linalg.norm(hx)))
        if np.linalg.norm(hx) < tol:
            return OptimizationResult(x=x, fun=float(f(x)), nit=k+1, success=True,
                                      message="Lagrangiano aumentado convergio",
                                      history=history, extra={"lambda": lam})
    return OptimizationResult(x=x, fun=float(f(x)), nit=max_outer, success=False,
                              message="Maximo de iteraciones externas",
                              history=history, extra={"lambda": lam})


def bordered_hessian_2d(grad_g, hess_lagrangian) -> np.ndarray:
    """Matriz Hessiana orlada para una restriccion en dos variables."""
    gg = np.asarray(grad_g, dtype=float).reshape(2)
    H = np.asarray(hess_lagrangian, dtype=float).reshape(2, 2)
    return np.block([[np.zeros((1, 1)), gg.reshape(1, 2)],
                     [gg.reshape(2, 1), H]])


def solve_lagrange_sympy(f_expr, constraints, variables):
    """Resuelve condiciones de Lagrange con SymPy si esta instalado.

    constraints es una lista de expresiones h_i(x)=0.
    """
    try:
        import sympy as sp
    except ImportError as exc:
        raise ImportError("Se requiere sympy para solve_lagrange_sympy") from exc
    lambdas = sp.symbols(f"lambda0:{len(constraints)}")
    L = f_expr + sum(lam * con for lam, con in zip(lambdas, constraints))
    eqs = [sp.diff(L, v) for v in variables] + list(constraints)
    sols = sp.solve(eqs, list(variables) + list(lambdas), dict=True)
    return sols
