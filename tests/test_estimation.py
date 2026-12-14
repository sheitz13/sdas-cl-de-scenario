"""Tests des estimateurs de alpha (src/sdas/estimation.py), notamment les
méthodes du PDF Estimation_de_alpha.pdf : MCNL (éq. 10) et MAP (éq. 11)."""

import numpy as np
import pytest

from sdas.config import SimulationConfig
from sdas.estimation import estimate, map_dirichlet, regression_log
from sdas.simulation import simulate


def _data(P=4, M=12, beta=2.0, seed=0):
    return simulate(SimulationConfig(P=P, M=M, beta=beta), rng=np.random.default_rng(seed))


def _assert_simplexe(a, P):
    assert a.shape == (P,)
    assert np.all(a >= 0)
    assert np.isclose(a.sum(), 1.0)


def test_mcnl_retrouve_alpha_sur_donnees_ideales():
    # si x_m = (H alpha_true)_m * exp(-gamma_E), alors ln x_m + gamma_E = ln(H alpha_true)_m :
    # le résidu de l'éq. (10) est nul en alpha_true, donc MCNL le retrouve
    data = _data()
    alpha_true = np.array([0.5, 0.3, 0.15, 0.05])
    x = (data.H @ alpha_true) * np.exp(-np.euler_gamma)
    a = regression_log(data.H, x)
    _assert_simplexe(a, data.config.P)
    assert np.allclose(a, alpha_true, atol=1e-4)


def test_mcnl_respecte_simplexe_avec_bruit():
    data = _data()
    a = estimate(data.H, data.x, method="mcnl")
    _assert_simplexe(a, data.config.P)
    # objectif (éq. 10) meilleur (ou égal) qu'en alpha_reel
    gamma_e = float(np.euler_gamma)

    def obj(al):
        r = np.log(data.x) + gamma_e - np.log(data.H @ al)
        return float(r @ r)

    assert obj(a) <= obj(data.alpha_reel) + 1e-8


def test_map_gamma_1_sans_bruit_retrouve_alpha():
    # gamma = 1 : l'a priori Dirichlet disparaît (gamma-1 = 0), MAP = EMV contraint ;
    # sans bruit (x = H alpha_true), on retrouve alpha_true
    data = _data()
    alpha_true = np.array([0.5, 0.3, 0.15, 0.05])
    x_sans_bruit = data.H @ alpha_true
    a = map_dirichlet(data.H, x_sans_bruit, gamma=1.0)
    _assert_simplexe(a, data.config.P)
    assert np.allclose(a, alpha_true, atol=1e-4)


def test_map_gamma_sup_1_composantes_strictement_positives():
    data = _data()
    a = estimate(data.H, data.x, method="map", gamma=3.0)
    _assert_simplexe(a, data.config.P)
    assert np.all(a > 0)  # barrière log de l'éq. (11)


def test_map_gamma_invalide():
    data = _data()
    with pytest.raises(ValueError, match="gamma"):
        map_dirichlet(data.H, data.x, gamma=0.0)


def test_estimate_methode_inconnue():
    data = _data()
    with pytest.raises(NotImplementedError, match="méthodes disponibles"):
        estimate(data.H, data.x, method="bidon")
