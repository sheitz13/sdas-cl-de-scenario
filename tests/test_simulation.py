"""Tests unitaires de la simulation et du modèle."""

import numpy as np
import pytest

from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.experiments import monte_carlo_crlb
from sdas.model import cramer_rao_bound, fisher_information
from sdas.simulation import simulate


def test_shapes_et_contrainte_simplexe():
    data = simulate(SimulationConfig(P=3, M=10, beta=2.0))
    assert data.H.shape == (10, 3)
    assert data.alpha_reel.shape == (3,)
    assert data.h_r.shape == (10,)
    assert data.x.shape == (10,)
    # alpha_reel sur le simplexe : positif, de somme 1
    assert np.all(data.alpha_reel >= 0)
    assert np.isclose(np.sum(data.alpha_reel), 1.0)
    # h_r = H @ alpha_reel : combinaison convexe, donc h_r dans ]0, 1]
    assert np.allclose(data.h_r, data.H @ data.alpha_reel)
    assert np.all((data.h_r > 0) & (data.h_r <= 1.0))
    # une exponentielle est positive ; V = U**beta est dans [0, 1]
    assert np.all(data.x >= 0)
    assert np.all((data.H >= 0) & (data.H <= 1))


def test_nouveaux_tirages_a_chaque_appel():
    # aucune graine n'est fixée : deux appels doivent donner des tirages différents
    a = simulate(SimulationConfig(P=3, M=10))
    b = simulate(SimulationConfig(P=3, M=10))
    assert not np.array_equal(a.x, b.x)
    assert not np.array_equal(a.H, b.H)
    assert not np.array_equal(a.alpha_reel, b.alpha_reel)


def test_config_invalide():
    with pytest.raises(ValueError, match="M .* >= P"):
        SimulationConfig(P=5, M=3)
    with pytest.raises(ValueError, match="beta"):
        SimulationConfig(beta=0)
    with pytest.raises(ValueError, match="dirichlet_alpha"):
        SimulationConfig(dirichlet_alpha=-1.0)


def test_crlb_symetrique_definie_positive():
    data = simulate(SimulationConfig(P=4, M=8))
    crlb = cramer_rao_bound(data.H, data.h_r)
    assert crlb.shape == (4, 4)
    assert np.allclose(crlb, crlb.T)
    assert np.all(np.linalg.eigvalsh(crlb) > 0)


def test_fisher_definie_positive_et_inverse_de_crlb():
    data = simulate(SimulationConfig(P=4, M=8))
    fisher = fisher_information(data.H, data.h_r)
    assert np.allclose(fisher, fisher.T)
    assert np.all(np.linalg.eigvalsh(fisher) > 0)
    crlb = cramer_rao_bound(data.H, data.h_r)
    assert np.allclose(crlb @ fisher, np.eye(4), atol=1e-8)


def test_monte_carlo_crlb_definie_positive():
    config = SimulationConfig(P=3, M=8)
    moy = monte_carlo_crlb(config, n_simulations=10)
    assert moy.shape == (3, 3)
    assert np.allclose(moy, moy.T)
    assert np.all(np.linalg.eigvalsh(moy) > 0)
    with pytest.raises(ValueError, match="n_simulations"):
        monte_carlo_crlb(config, n_simulations=0)


def test_estimation_sans_bruit_retrouve_alpha():
    data = simulate(SimulationConfig(P=3, M=6))
    alpha_true = np.array([0.5, 0.3, 0.2])  # sur le simplexe
    x_sans_bruit = data.H @ alpha_true
    estime = estimate(data.H, x_sans_bruit, method="lstsq_simplexe")
    assert np.allclose(estime, alpha_true, atol=1e-6)


def test_estimation_respecte_le_simplexe():
    data = simulate(SimulationConfig(P=4, M=12))
    a = estimate(data.H, data.x, method="lstsq_simplexe")
    assert np.all(a >= -1e-8)
    assert np.isclose(np.sum(a), 1.0, atol=1e-8)


def test_methode_inconnue_non_definie():
    data = simulate(SimulationConfig(P=3, M=6))
    with pytest.raises(NotImplementedError):
        estimate(data.H, data.x, method="maximum_vraisemblance")
