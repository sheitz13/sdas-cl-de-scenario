"""Tests du retrait de capteurs (theorie_retrait_capteurs.md) et des nouveautés associées."""

import numpy as np
import pytest

from sdas.capteurs import (
    bcr_sans_capteur,
    chemin_glouton,
    classement_capteurs,
    contribution_fisher,
    courbe_bcr_exhaustive,
    courbe_bcr_gloutonne,
    courbe_bcr_sur_chemin,
    retrait_glouton,
    valeur_critere,
)
from sdas.config import SimulationConfig
from sdas.estimation import estimate, maximum_vraisemblance_newton, projection_simplexe
from sdas.experiments import monte_carlo_classement_capteurs
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint, fisher_information
from sdas.simulation import sample_H, simulate


def _data(P=4, M=10, beta=2.0, seed=0):
    return simulate(SimulationConfig(P=P, M=M, beta=beta), rng=np.random.default_rng(seed))


def test_contribution_fisher_somme_sur_les_capteurs():
    data = _data()
    mat_info = fisher_information(data.H, data.h_r)
    somme = sum(contribution_fisher(data.H, data.h_r, i) for i in range(data.config.M))
    assert np.allclose(somme, mat_info)
    # chaque contribution est de rang 1
    c = contribution_fisher(data.H, data.h_r, 0)
    assert np.linalg.matrix_rank(c) == 1
    assert np.allclose(c, np.outer(data.H[0], data.H[0]) / data.h_r[0] ** 2)


def test_bcr_sans_capteur_egal_inverse_somme_capteurs_restants():
    # BCR_{-i} par la définition == inverse de la somme des contributions des M-1 capteurs restants
    data = _data()
    for i in (0, 3, data.config.M - 1):
        masque = np.ones(data.config.M, dtype=bool)
        masque[i] = False
        I_moins_i = fisher_information(data.H[masque], data.h_r[masque])
        attendu = np.linalg.inv(I_moins_i)
        obtenu = bcr_sans_capteur(data.H, data.h_r, i)
        assert np.allclose(obtenu, attendu, rtol=1e-8, atol=1e-10)


def test_bcr_sans_capteur_symetrique_definie_positive():
    data = _data()
    for i in range(data.config.M):
        b = bcr_sans_capteur(data.H, data.h_r, i)
        assert b.shape == (data.config.P, data.config.P)
        assert np.allclose(b, b.T)
        assert np.all(np.linalg.eigvalsh(b) > 0)


def test_classement_i_star_est_argmin_du_critere():
    for critere in ("trace", "h_r"):
        data = _data()
        cl = classement_capteurs(data.H, data.h_r, critere=critere)
        # tri croissant : du plus sûr à retirer au plus critique, i* en tête
        assert np.all(np.diff(cl.valeurs_sans) >= 0)
        assert cl.capteurs[0] == cl.i_star
        # cohérence : i* = argmin_i du critère calculé directement, capteur par capteur
        valeurs = [
            valeur_critere(data.H, bcr_sans_capteur(data.H, data.h_r, i), critere)
            for i in range(data.config.M)
        ]
        assert cl.i_star == int(np.argmin(valeurs))
        assert np.isclose(cl.valeurs_sans[0], min(valeurs))
        if critere == "trace":
            b = [np.trace(bcr_sans_capteur(data.H, data.h_r, i)) for i in range(data.config.M)]
            assert b[cl.i_star] <= min(b) + 1e-12


def test_retrait_glouton_exige_m_moins_k_superieur_egal_p():
    data = _data(P=4, M=10)
    with pytest.raises(ValueError, match="M - k >= P"):
        retrait_glouton(data.H, data.h_r, k=7)  # 10 - 7 = 3 < P = 4
    with pytest.raises(ValueError, match="M - k >= P"):
        retrait_glouton(data.H, data.h_r, k=-1)


def test_retrait_glouton_coherent():
    data = _data(P=3, M=10)
    k = 4
    H_r, h_r_r, retires = retrait_glouton(data.H, data.h_r, k=k, critere="h_r")
    assert H_r.shape == (10 - k, 3)
    assert h_r_r.shape == (10 - k,)
    assert len(retires) == k
    assert len(set(retires)) == k  # pas de capteur retiré deux fois
    # le premier retiré est bien le i* du classement complet
    cl = classement_capteurs(data.H, data.h_r, critere="h_r")
    assert retires[0] == cl.i_star
    # les lignes restantes sont bien celles de H d'origine
    assert np.allclose(H_r, data.H[sorted(set(range(10)) - set(retires))])


def test_courbe_bcr_exhaustive_decroissante_et_coherente():
    data = _data(P=3, M=6)
    for critere in ("trace", "h_r"):
        points = courbe_bcr_exhaustive(data.H, data.h_r, critere=critere)
        # un point par taille de M à P
        assert [m for m, _ in points] == [6, 5, 4, 3]
        # à m = M : critère de la BCR complète
        bcr = cramer_rao_bound(data.H, data.h_r)
        assert np.isclose(points[0][1], valeur_critere(data.H, bcr, critere))
        # à m = M - 1 : min sur les M sous-ensembles « tous sauf un » = classement
        cl = classement_capteurs(data.H, data.h_r, critere=critere)
        assert np.isclose(points[1][1], cl.valeurs_sans.min())
    # monotonie garantie pour "trace" : I croît (Löwner) avec les capteurs,
    # donc BCR décroît, donc trace(BCR) croît quand m décroît
    points = courbe_bcr_exhaustive(data.H, data.h_r, critere="trace")
    vals = [v for _, v in points]
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))


def test_courbe_bcr_exhaustive_cas_mini_m_egal_p():
    data = _data(P=2, M=2)
    points = courbe_bcr_exhaustive(data.H, data.h_r, critere="trace")
    assert len(points) == 1
    assert points[0][0] == 2
    bcr = cramer_rao_bound(data.H, data.h_r)
    assert np.isclose(points[0][1], np.trace(bcr))


def test_courbe_bcr_gloutonne_coherente_avec_retrait_glouton():
    data = _data(P=3, M=8)
    for critere in ("trace", "h_r"):
        points = courbe_bcr_gloutonne(data.H, data.h_r, critere=critere)
        assert [m for m, _ in points] == [8, 7, 6, 5, 4, 3]
        # le glouton est toujours au-dessus (ou égal) du min exhaustif
        exh = dict(courbe_bcr_exhaustive(data.H, data.h_r, critere=critere))
        for m, v in points:
            assert v >= exh[m] - 1e-9
        # cohérence avec retrait_glouton : même valeur finale à m = P
        H_r, h_r_r, _ = retrait_glouton(data.H, data.h_r, k=8 - 3, critere=critere)
        bcr_f = cramer_rao_bound(H_r, h_r_r)
        assert np.isclose(points[-1][1], valeur_critere(data.H, bcr_f, critere))


def test_chemin_glouton_et_courbe_sur_chemin_deux_h_r():
    """chemin_glouton + courbe_bcr_sur_chemin : deux h_r évalués sur le MÊME chemin."""
    data = _data(P=3, M=8)
    H = data.H
    chemin = chemin_glouton(H, data.h_r, critere="h_r")
    # tailles décroissantes de M à P, chaque étape retire un capteur
    assert [len(s) for s in chemin] == [8, 7, 6, 5, 4, 3]
    # courbe_bcr_gloutonne == courbe sur le chemin avec le même h_r
    assert courbe_bcr_gloutonne(H, data.h_r, critere="h_r") == courbe_bcr_sur_chemin(
        H, chemin, data.h_r, critere="h_r"
    )
    # même chemin, autre h_r (alpha = 1/P) : mêmes m, valeurs comparables/différentes
    h_r0 = H @ np.full(3, 1.0 / 3)
    pts0 = courbe_bcr_sur_chemin(H, chemin, h_r0, critere="h_r")
    pts_reel = courbe_bcr_sur_chemin(H, chemin, data.h_r, critere="h_r")
    assert [m for m, _ in pts0] == [m for m, _ in pts_reel] == [8, 7, 6, 5, 4, 3]
    assert any(not np.isclose(v0, vr) for (_, v0), (_, vr) in zip(pts0, pts_reel, strict=True))


def test_monte_carlo_classement_avec_seed_reproductible_sans_seed_different():
    config = SimulationConfig(P=3, M=8)
    a = monte_carlo_classement_capteurs(config, n_simulations=5, critere="trace", seed=42)
    b = monte_carlo_classement_capteurs(config, n_simulations=5, critere="trace", seed=42)
    assert np.array_equal(a.valeurs_moyennes, b.valeurs_moyennes)
    assert a.i_star == b.i_star
    c = monte_carlo_classement_capteurs(config, n_simulations=5, critere="trace")
    d = monte_carlo_classement_capteurs(config, n_simulations=5, critere="trace")
    assert not np.array_equal(c.valeurs_moyennes, d.valeurs_moyennes)
    # fréquences : somme = 1, i* cohérent avec la moyenne des valeurs
    assert np.isclose(a.frequences_i_star.sum(), 1.0)
    assert a.i_star == int(np.argmin(a.valeurs_moyennes))
    assert a.valeurs_moyennes.shape == (config.M,)
    with pytest.raises(ValueError, match="n_simulations"):
        monte_carlo_classement_capteurs(config, n_simulations=0)
    with pytest.raises(ValueError, match="critère"):
        monte_carlo_classement_capteurs(config, n_simulations=2, critere="bidon")


def test_bcr_contrainte_simplexe():
    data = _data(P=4, M=10)
    bcr = cramer_rao_bound(data.H, data.h_r)
    bcr_cont = cramer_rao_bound_contraint(data.H, data.h_r)
    P = data.config.P
    assert bcr_cont.shape == (P, P)
    assert np.allclose(bcr_cont, bcr_cont.T)
    # propriété de la contrainte : BCR_cont @ 1 = 0 (éq. (15))
    assert np.allclose(bcr_cont @ np.ones(P), 0.0, atol=1e-10)
    # la contrainte ne peut qu'abaisser la borne : trace(BCR_cont) <= trace(BCR)
    assert np.trace(bcr_cont) <= np.trace(bcr) + 1e-10


def test_h0_echelle_des_capteurs():
    rng = np.random.default_rng(0)
    config = SimulationConfig(P=3, M=5, h0=2.0)
    H = sample_H(config, rng)
    assert np.allclose(config.h0, 2.0)
    rng = np.random.default_rng(0)
    H_ref = sample_H(SimulationConfig(P=3, M=5), rng)
    assert np.allclose(H, 2.0 * H_ref)  # h0 scalaire appliqué à tous les capteurs
    # vecteur h0 par capteur
    h0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    config_v = SimulationConfig(P=3, M=5, h0=h0)
    rng = np.random.default_rng(0)
    H_v = sample_H(config_v, rng)
    rng = np.random.default_rng(0)
    assert np.allclose(H_v, sample_H(SimulationConfig(P=3, M=5), rng) * h0[:, None])
    # validations
    with pytest.raises(ValueError, match="h0"):
        SimulationConfig(P=3, M=5, h0=np.ones(4))
    with pytest.raises(ValueError, match="h0"):
        SimulationConfig(P=3, M=5, h0=0.0)


def test_projection_simplexe():
    p = projection_simplexe(np.array([0.5, 0.7, -0.2]))
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(projection_simplexe(np.array([0.2, 0.3, 0.5])), [0.2, 0.3, 0.5])


def test_emv_newton_sans_bruit_retrouve_alpha_et_respecte_simplexe():
    data = _data(P=3, M=8)
    alpha_true = np.array([0.5, 0.3, 0.2])
    x_sans_bruit = data.H @ alpha_true
    a = estimate(data.H, x_sans_bruit, method="emv_newton")
    assert np.allclose(a, alpha_true, atol=1e-6)
    a_bruit = maximum_vraisemblance_newton(data.H, data.x)
    assert np.all(a_bruit >= 0)
    assert np.isclose(a_bruit.sum(), 1.0)


def test_emv_newton_line_search_ne_degrade_pas_la_vraisemblance():
    data = _data(P=3, M=8)
    a0 = projection_simplexe(estimate(data.H, data.x, method="lstsq"))
    a1 = maximum_vraisemblance_newton(data.H, data.x)

    def nlv(a):  # -l(alpha), éq. (6)
        mu = np.clip(data.H @ a, 1e-12, None)
        return float(np.sum(np.log(mu) + data.x / mu))

    assert nlv(a1) <= nlv(a0) + 1e-9  # la line search garantit la descente
    assert np.all(a1 >= 0) and np.isclose(a1.sum(), 1.0)


def test_emv_newton_converge_sur_donnees_bruitees():
    import warnings

    for seed in range(5):
        data = _data(P=3, M=8, seed=seed)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            maximum_vraisemblance_newton(data.H, data.x)
        assert not any("pas de convergence" in str(x.message) for x in w), f"seed={seed}"


def test_valeur_critere_det_et_lambda_max():
    data = _data()
    bcr = cramer_rao_bound(data.H, data.h_r)
    signe, logdet = np.linalg.slogdet(bcr)
    assert np.isclose(valeur_critere(data.H, bcr, "det"), signe * logdet)
    assert np.isclose(valeur_critere(data.H, bcr, "lambda_max"), np.linalg.eigvalsh(bcr)[-1])
    # le classement fonctionne avec les nouveaux critères (tri croissant, i* en tête)
    for critere in ("det", "lambda_max"):
        cl = classement_capteurs(data.H, data.h_r, critere=critere)
        assert np.all(np.diff(cl.valeurs_sans) >= 0)
        assert cl.capteurs[0] == cl.i_star
    with pytest.raises(ValueError, match="critère inconnu"):
        valeur_critere(data.H, bcr, "bidon")
