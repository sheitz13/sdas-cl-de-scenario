"""Estimation des coefficients de mélange alpha à partir des mesures x et de H.

Le modèle impose la contrainte du simplexe : alpha[j] >= 0 et sum_j alpha[j] = 1.
Méthodes disponibles (cf. Estimation_de_alpha.pdf) :
- `lstsq` : moindres carrés sans contrainte (MCO, éq. (5)) — référence ;
- `lstsq_simplexe` : moindres carrés sous contrainte du simplexe (défaut) ;
- `emv_newton` : maximum de vraisemblance par Newton-Raphson initialisé par MCO
  projeté sur le simplexe (éq. (6)-(9)) ;
- `mcnl` : régression logarithmique sur ln x_m (éq. (10)) — robuste aux pics ;
- `map` : estimateur bayésien MAP avec a priori Dirichlet (éq. (11)) — régularise
  quand H est mal conditionnée (beta petit).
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


def _slsqp_simplexe(
    objective: Callable[[np.ndarray], float],
    jacobian: Callable[[np.ndarray], np.ndarray],
    x0_list: list[np.ndarray],
    P: int,
    nom: str,
    borne_inf: float = 0.0,
) -> np.ndarray:
    """Minimise `objective` sur le simplexe {a >= borne_inf, sum a = 1} par SLSQP.

    SLSQP peut échouer (« positive directional derivative for linesearch »)
    depuis un mauvais point de départ : on essaie chaque x0 de `x0_list`
    (typiquement le centre du simplexe, puis le MCO projeté) avant d'abandonner.
    """
    constraints = [
        {"type": "eq", "fun": lambda a: float(np.sum(a) - 1.0), "jac": lambda a: np.ones_like(a)}
    ]
    bounds = [(borne_inf, 1.0)] * P
    meilleur = None
    for x0 in x0_list:
        result = minimize(
            objective,
            x0,
            jac=jacobian,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if result.success:
            return result.x
        # SLSQP peut signaler un échec (« positive directional derivative »)
        # alors qu'il a quasi-convergé : on garde le meilleur point trouvé
        if meilleur is None or objective(result.x) < objective(meilleur.x):
            meilleur = result
    return meilleur.x


def _points_initiaux(H: np.ndarray, x: np.ndarray, P: int) -> list[np.ndarray]:
    """Points de départ pour SLSQP : centre du simplexe, puis MCO projeté sur le simplexe."""
    mco = projection_simplexe(least_squares(H, x))
    mco = np.clip(mco, 1e-12, None)  # composantes strictement positives
    mco /= mco.sum()
    return [np.full(P, 1.0 / P), mco]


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

    return _slsqp_simplexe(objective, jacobian, _points_initiaux(H, x, P), P, "lstsq_simplexe")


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
    H: np.ndarray, x: np.ndarray, max_iter: int = 500, tol: float = 1e-10
) -> np.ndarray:
    """EMV par Newton-Raphson initialisé par MCO projeté sur le simplexe (éq. (6)-(9) du PDF).

    Log-vraisemblance (éq. (6)) : l(alpha) = -sum_m [ ln(Hα)_m + x_m / (Hα)_m ].
    Itération (éq. (9)) : alpha <- P_{Delta_P}( alpha - Hess^-1 grad ),
    avec grad = H^T ((x - Hα) / (Hα)^⊙2) (éq. (7)) et
    Hess = H^T diag((Hα - 2x) / (Hα)^⊙3) H (éq. (8)).

    Robustesse : la log-vraisemblance n'est PAS globalement concave (le PDF le
    dit), donc le pas de Newton pur peut monter au lieu de descendre. On ajoute
    une **line search** (pas t divisé par 2 jusqu'à ce que -l diminue) : le pas
    projeté n'est accepté que s'il améliore la vraisemblance. Émet un warning
    si `max_iter` est atteint sans converger.
    """
    import warnings

    alpha = projection_simplexe(least_squares(H, x))
    # composantes strictement positives pour éviter les divisions par zéro
    alpha = np.clip(alpha, 1e-12, None)
    alpha /= alpha.sum()

    def neg_log_vrais(a: np.ndarray) -> float:
        mu = np.clip(H @ a, 1e-12, None)
        return float(np.sum(np.log(mu) + x / mu))  # = -l(alpha)

    f = neg_log_vrais(alpha)
    for _ in range(max_iter):
        mu = np.clip(H @ alpha, 1e-12, None)
        grad = H.T @ ((x - mu) / mu**2)  # éq. (7)
        hess = H.T @ (((mu - 2.0 * x) / mu**3)[:, np.newaxis] * H)  # éq. (8)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        # line search : on n'accepte le pas projeté que s'il diminue -l
        t = 1.0
        alpha_new, f_new = alpha, f
        for _ in range(30):
            cand = projection_simplexe(alpha - t * step)  # éq. (9)
            cand = np.clip(cand, 1e-12, None)
            cand /= cand.sum()
            f_cand = neg_log_vrais(cand)
            if f_cand <= f + 1e-12:
                alpha_new, f_new = cand, f_cand
                break
            t *= 0.5
        if np.linalg.norm(alpha_new - alpha, ord=np.inf) < tol:
            return alpha_new
        if f_new >= f - 1e-10 * max(1.0, abs(f)):
            # stagnation : -l n'améliore quasiment plus -> point stationnaire
            return alpha_new
        alpha, f = alpha_new, f_new
    warnings.warn(f"EMV Newton : pas de convergence en {max_iter} itérations")
    return alpha


def regression_log(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Régression logarithmique (MCNL sur ln x_m), éq. (10) du PDF.

    Avec x_m = (Hα)_m · E_m et E_m ~ Exp(1), on a E[ln x_m] = ln(Hα)_m - γ_E
    (γ_E = constante d'Euler-Mascheroni) et Var(ln x_m) = π²/6 (homoscédastique) :

        alpha_hat = argmin_{alpha dans Δ_P} sum_m (ln x_m + γ_E - ln(Hα)_m)²

    Le bruit multiplicatif devient additif et de variance constante : robuste
    aux réalisations extrêmes de la loi exponentielle.
    """
    P = H.shape[1]
    gamma_e = float(np.euler_gamma)
    log_x = np.log(np.clip(x, 1e-12, None))

    def objective(a: np.ndarray) -> float:
        r = log_x + gamma_e - np.log(np.clip(H @ a, 1e-12, None))
        return float(r @ r)

    def jacobian(a: np.ndarray) -> np.ndarray:
        mu = np.clip(H @ a, 1e-12, None)
        r = log_x + gamma_e - np.log(mu)
        return -2.0 * (H.T @ (r / mu))

    return _slsqp_simplexe(
        objective, jacobian, _points_initiaux(H, x, P), P, "mcnl", borne_inf=1e-12
    )


def map_dirichlet(H: np.ndarray, x: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    """Estimateur bayésien MAP avec a priori Dirichlet(gamma, ..., gamma), éq. (11) du PDF.

        alpha_hat = argmax_{1^T alpha = 1}  l(alpha) + (gamma - 1) * sum_p ln alpha_p

    avec l(alpha) = -sum_m [ln(Hα)_m + x_m/(Hα)_m] (éq. (6)). La barrière
    logarithmique (gamma > 1) régularise l'inversion quand H est mal
    conditionnée (beta -> 0) et garantit alpha_p > 0.
    """
    if gamma <= 0:
        raise ValueError(f"gamma doit être > 0 (reçu : {gamma})")
    P = H.shape[1]

    def objective(a: np.ndarray) -> float:
        # on minimise -l(alpha) - (gamma-1) * sum ln alpha_p
        mu = np.clip(H @ a, 1e-12, None)
        return float(np.sum(np.log(mu) + x / mu) - (gamma - 1.0) * np.sum(np.log(a)))

    def jacobian(a: np.ndarray) -> np.ndarray:
        mu = np.clip(H @ a, 1e-12, None)
        return H.T @ ((mu - x) / mu**2) - (gamma - 1.0) / a

    return _slsqp_simplexe(
        objective, jacobian, _points_initiaux(H, x, P), P, "map", borne_inf=1e-12
    )


_METHODS: dict[str, Estimator] = {
    "lstsq": least_squares,
    "moindres_carres": least_squares,
    "lstsq_simplexe": least_squares_simplex,
    "moindres_carres_simplexe": least_squares_simplex,
    "emv_newton": maximum_vraisemblance_newton,
    "emv": maximum_vraisemblance_newton,
    "maximum_vraisemblance_newton": maximum_vraisemblance_newton,
    "mcnl": regression_log,
    "regression_log": regression_log,
    "map": map_dirichlet,
    "map_dirichlet": map_dirichlet,
}


def methodes_disponibles() -> list[str]:
    """Liste des noms de méthodes d'estimation enregistrées."""
    return sorted(_METHODS)


NOMS_AFFICHAGE: dict[str, str] = {
    "lstsq": "MCO (moindres carrés)",
    "lstsq_simplexe": "MC sous contrainte simplexe",
    "emv_newton": "EMV Newton-Raphson (init. MCO)",
    "mcnl": "MCNL (régression log)",
    "map": "MAP (a priori Dirichlet)",
}
"""Noms lisibles des estimateurs pour les légendes de graphes et tableaux."""


def nom_affichage(methode: str) -> str:
    """Nom affiché d'une méthode (ex. dans les légendes) : 'lstsq' -> 'MCO (moindres carrés)'."""
    return NOMS_AFFICHAGE.get(methode, methode)


def estimate(
    H: np.ndarray, x: np.ndarray, method: str = "lstsq_simplexe", gamma: float = 2.0
) -> np.ndarray:
    """Estime alpha avec la méthode demandée (par défaut : moindres carrés sur le simplexe).

    `gamma` n'est utilisé que par la méthode `map` (a priori Dirichlet).
    Lève NotImplementedError si la méthode n'a pas encore été définie.
    """
    try:
        estimator = _METHODS[method]
    except KeyError:
        raise NotImplementedError(
            f"méthode '{method}' à définir plus tard ; méthodes disponibles : {sorted(_METHODS)}"
        ) from None
    if estimator is map_dirichlet:
        return estimator(H, x, gamma=gamma)
    return estimator(H, x)
