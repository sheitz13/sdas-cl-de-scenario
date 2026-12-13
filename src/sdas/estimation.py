"""Estimation des coefficients de mélange alpha à partir des mesures x et de H.

Le modèle impose la contrainte du simplexe : alpha[j] >= 0 et sum_j alpha[j] = 1.
Méthodes disponibles :
- `lstsq` : moindres carrés sans contrainte (référence) ;
- `lstsq_simplexe` : moindres carrés sous contrainte du simplexe (méthode par défaut) ;
- `emv_newton` : maximum de vraisemblance par Newton-Raphson initialisé par MCO
  projeté sur le simplexe (éq. (6)-(9) du PDF), pour comparer l'erreur réelle de
  l'estimation à la BCR prédite.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize

Estimator = Callable[[np.ndarray, np.ndarray], np.ndarray]


def least_squares(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Moindres carrés sans contrainte : alpha = argmin ||x - H · alpha||²."""
    alpha, *_ = np.linalg.lstsq(H, x, rcond=None)
    return alpha


def least_squares_simplex(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Moindres carrés sous contrainte : argmin ||x - H·alpha||² avec alpha >= 0 et sum alpha = 1.

    Problème convexe (QP) résolu par SLSQP.
    """
    P = H.shape[1]

    def objective(a: np.ndarray) -> float:
        r = x - H @ a
        return float(r @ r)

    def jacobian(a: np.ndarray) -> np.ndarray:
        return -2.0 * (H.T @ (x - H @ a))

    constraints = [
        {"type": "eq", "fun": lambda a: float(np.sum(a) - 1.0), "jac": lambda a: np.ones_like(a)}
    ]
    result = minimize(
        objective,
        np.full(P, 1.0 / P),
        jac=jacobian,
        bounds=[(0.0, 1.0)] * P,
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"échec de l'optimisation SLSQP : {result.message}")
    return result.x


def projection_simplexe(v: np.ndarray) -> np.ndarray:
    """Projection euclidienne P_{Delta_P} sur le simplexe {a >= 0, sum a = 1}.

    Algorithme classique (tri des composantes, Duchi et al. 2008) : c'est la
    projection utilisée à chaque itération de Newton-Raphson, éq. (9) du PDF.
    """
    n = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def maximum_vraisemblance_newton(
    H: np.ndarray, x: np.ndarray, max_iter: int = 100, tol: float = 1e-10
) -> np.ndarray:
    """EMV par Newton-Raphson initialisé par MCO projeté sur le simplexe (éq. (6)-(9) du PDF).

    Log-vraisemblance (éq. (6)) : l(alpha) = -sum_m [ ln(Hα)_m + x_m / (Hα)_m ].
    Itération (éq. (9)) : alpha <- P_{Delta_P}( alpha - Hess^-1 grad ),
    avec grad = H^T ((x - Hα) / (Hα)^⊙2) (éq. (7)) et
    Hess = H^T diag((Hα - 2x) / (Hα)^⊙3) H (éq. (8)).
    """
    alpha = projection_simplexe(least_squares(H, x))
    # composantes strictement positives pour éviter les divisions par zéro
    alpha = np.clip(alpha, 1e-12, None)
    alpha /= alpha.sum()
    for _ in range(max_iter):
        mu = np.clip(H @ alpha, 1e-12, None)
        grad = H.T @ ((x - mu) / mu**2)  # éq. (7)
        hess = H.T @ (((mu - 2.0 * x) / mu**3)[:, np.newaxis] * H)  # éq. (8)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        alpha_new = projection_simplexe(alpha - step)  # éq. (9)
        if np.linalg.norm(alpha_new - alpha, ord=np.inf) < tol:
            return alpha_new
        alpha = alpha_new
    return alpha


_METHODS: dict[str, Estimator] = {
    "lstsq": least_squares,
    "moindres_carres": least_squares,
    "lstsq_simplexe": least_squares_simplex,
    "moindres_carres_simplexe": least_squares_simplex,
    "emv_newton": maximum_vraisemblance_newton,
    "emv": maximum_vraisemblance_newton,
    "maximum_vraisemblance_newton": maximum_vraisemblance_newton,
}


def estimate(H: np.ndarray, x: np.ndarray, method: str = "lstsq_simplexe") -> np.ndarray:
    """Estime alpha avec la méthode demandée (par défaut : moindres carrés sur le simplexe).

    Lève NotImplementedError si la méthode n'a pas encore été définie.
    """
    try:
        estimator = _METHODS[method]
    except KeyError:
        raise NotImplementedError(
            f"méthode '{method}' à définir plus tard ; méthodes disponibles : {sorted(_METHODS)}"
        ) from None
    return estimator(H, x)
