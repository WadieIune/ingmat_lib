from __future__ import annotations

from typing import Callable, Union
import numpy as np
from .utils import OptimizationResult
from .finite_differences import gradient as numerical_gradient, hessian as numerical_hessian
from .line_search import armijo_backtracking, exact_line_search


def gradient_descent(f: Callable[[np.ndarray], float],
                     grad: Callable[[np.ndarray], np.ndarray] | None,
                     x0,
                     step: Union[str, float, Callable[[np.ndarray, np.ndarray], float]] = "armijo",
                     tol: float = 1e-6,
                     max_iter: int = 500,
                     line_bounds=(0.0, 1.0)) -> OptimizationResult:
    """Descenso por gradiente con paso fijo, Armijo o busqueda exacta 1D."""
    x = np.asarray(x0, dtype=float)
    if grad is None:
        grad = lambda z: numerical_gradient(f, z)
    history = []
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        ng = np.linalg.norm(g)
        fx = float(f(x))
        history.append((x.copy(), fx, ng))
        if ng < tol:
            return OptimizationResult(x=x, fun=fx, nit=k, success=True,
                                      message="Gradiente pequeno", history=history)
        d = -g
        if isinstance(step, (int, float)):
            alpha = float(step)
        elif step == "armijo":
            alpha = armijo_backtracking(f, grad, x, d)
        elif step == "exact":
            alpha = exact_line_search(f, x, d, a=line_bounds[0], b=line_bounds[1], tol=tol)
        elif callable(step):
            alpha = float(step(x, d))
        else:
            raise ValueError("step debe ser numero, 'armijo', 'exact' o callable")
        x_new = x + alpha * d
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            return OptimizationResult(x=x, fun=float(f(x)), nit=k+1, success=True,
                                      message="Paso pequeno", history=history)
        x = x_new
    return OptimizationResult(x=x, fun=float(f(x)), nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)


def newton_nd(f: Callable[[np.ndarray], float],
              grad: Callable[[np.ndarray], np.ndarray] | None,
              hess: Callable[[np.ndarray], np.ndarray] | None,
              x0,
              tol: float = 1e-8,
              max_iter: int = 100,
              damping: bool = True) -> OptimizationResult:
    """Metodo de Newton multidimensional para optimizacion sin restricciones."""
    x = np.asarray(x0, dtype=float)
    if grad is None:
        grad = lambda z: numerical_gradient(f, z)
    if hess is None:
        hess = lambda z: numerical_hessian(f, z)
    history = []
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        H = np.asarray(hess(x), dtype=float)
        fx = float(f(x))
        history.append((x.copy(), fx, np.linalg.norm(g)))
        if np.linalg.norm(g) < tol:
            return OptimizationResult(x=x, fun=fx, nit=k, success=True,
                                      message="Newton convergio", history=history)
        try:
            p = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            p = -np.linalg.pinv(H) @ g
        if float(np.dot(g, p)) >= 0:
            p = -g
        alpha = armijo_backtracking(f, grad, x, p) if damping else 1.0
        x_new = x + alpha * p
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            return OptimizationResult(x=x, fun=float(f(x)), nit=k+1, success=True,
                                      message="Paso pequeno", history=history)
        x = x_new
    return OptimizationResult(x=x, fun=float(f(x)), nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)


def bfgs(f: Callable[[np.ndarray], float],
         grad: Callable[[np.ndarray], np.ndarray] | None,
         x0,
         tol: float = 1e-8,
         max_iter: int = 200) -> OptimizationResult:
    """Metodo cuasi-Newton BFGS con busqueda de Armijo."""
    x = np.asarray(x0, dtype=float)
    n = x.size
    Hinv = np.eye(n)
    if grad is None:
        grad = lambda z: numerical_gradient(f, z)
    g = np.asarray(grad(x), dtype=float)
    history = []
    for k in range(max_iter):
        fx = float(f(x))
        history.append((x.copy(), fx, np.linalg.norm(g)))
        if np.linalg.norm(g) < tol:
            return OptimizationResult(x=x, fun=fx, nit=k, success=True,
                                      message="BFGS convergio", history=history)
        p = -Hinv @ g
        if np.dot(g, p) >= 0:
            p = -g
            Hinv = np.eye(n)
        alpha = armijo_backtracking(f, grad, x, p)
        x_new = x + alpha*p
        g_new = np.asarray(grad(x_new), dtype=float)
        s = x_new - x
        y = g_new - g
        ys = float(np.dot(y, s))
        if ys > 1e-14:
            rho = 1.0 / ys
            I = np.eye(n)
            V = I - rho * np.outer(s, y)
            Hinv = V @ Hinv @ V.T + rho * np.outer(s, s)
        x, g = x_new, g_new
    return OptimizationResult(x=x, fun=float(f(x)), nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)
