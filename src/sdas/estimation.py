"""Estimation des coefficients de mélange alpha à partir des mesures x et de H.

Le modèle impose la contrainte du simplexe : alpha[j] >= 0 et sum_j alpha[j] = 1.
Les différentes méthodes d'estimation seront choisies plus tard ; pour l'instant :
- `lstsq` : moindres carrés sans contrainte (référence) ;
- `lstsq_simplexe` : moindres carrés sous contrainte du simplexe (méthode par défaut).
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


_METHODS: dict[str, Estimator] = {
    "lstsq": least_squares,
    "moindres_carres": least_squares,
    "lstsq_simplexe": least_squares_simplex,
    "moindres_carres_simplexe": least_squares_simplex,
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
