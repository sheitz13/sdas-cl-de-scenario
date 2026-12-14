"""Tests de la comparaison Monte-Carlo des estimateurs (EQM empirique vs BCR)."""

import numpy as np
import pytest

from sdas.cli import main
from sdas.config import SimulationConfig
from sdas.experiments import METHODES_COMPARAISON, comparer_methodes


def test_comparer_methodes_reproductible_avec_seed():
    config = SimulationConfig(P=3, M=6)
    a = comparer_methodes(config, ["emv_newton", "mcnl"], n_simulations=5, seed=42)
    b = comparer_methodes(config, ["emv_newton", "mcnl"], n_simulations=5, seed=42)
    assert a.methodes == ("emv_newton", "mcnl")
    assert a.eqm_moyen.shape == (2,)
    assert a.eqm_std.shape == (2,)
    assert (a.eqm_moyen == b.eqm_moyen).all()
    assert a.trace_bcr == b.trace_bcr
    # bornes : EQM >= 0, et BCR contrainte <= BCR sans contrainte (éq. (15)/(16))
    assert (a.eqm_moyen >= 0).all()
    assert a.trace_bcr_cont <= a.trace_bcr + 1e-12
    assert a.P == 3 and a.M == 6


def test_comparer_methodes_erreurs():
    config = SimulationConfig(P=3, M=6)
    with pytest.raises(ValueError, match="n_simulations"):
        comparer_methodes(config, ["emv_newton"], n_simulations=0)
    with pytest.raises(ValueError, match="inconnues"):
        comparer_methodes(config, ["bidon"], n_simulations=2)


def test_comparer_decomposition_eqm_egale_var_plus_biais2():
    config = SimulationConfig(P=3, M=6)
    comp = comparer_methodes(config, ["lstsq", "emv_newton"], n_simulations=6, seed=1)
    for j, m in enumerate(comp.methodes):
        var_tot = float(np.sum(comp.variance_err[m]))
        biais2 = float(np.sum(comp.biais[m] ** 2))
        # identité exacte sur les moyennes empiriques : E[||err||^2] = sum(Var) + sum(biais^2)
        assert abs(comp.eqm_moyen[j] - (var_tot + biais2)) < 1e-10
        assert comp.biais[m].shape == (config.P,)
        assert comp.variance_err[m].shape == (config.P,)
        assert (comp.variance_err[m] >= -1e-12).all()


def test_methodes_comparaison_par_defaut():
    # uniquement les deux estimateurs du TP retenus : MCO et EMV Newton
    assert set(METHODES_COMPARAISON) == {"lstsq", "emv_newton"}


def test_cli_comparer_produit_tableau_et_png(tmp_path, capsys):
    png = tmp_path / "comparaison.png"
    rc = main(
        [
            "--P",
            "3",
            "--M",
            "6",
            "--comparer",
            "5",
            "--methodes",
            "emv_newton,mcnl",
            "--png",
            str(png),
        ]
    )
    assert rc == 0
    assert png.exists() and png.stat().st_size > 0
    out = capsys.readouterr().out
    assert "Comparaison des estimateurs sur 5 simulations" in out
    assert "MCO (moindres carrés)" in out or "EMV Newton-Raphson (init. MCO)" in out
    assert "trace(BCR contrainte), éq. (16)" in out
    assert "Figure sauvegardée dans" in out


def test_oracle_reproductible_et_coherent():
    from sdas.experiments import monte_carlo_oracle_capteurs

    config = SimulationConfig(P=3, M=6)
    a = monte_carlo_oracle_capteurs(config, methode="lstsq_simplexe", n_simulations=4, seed=42)
    b = monte_carlo_oracle_capteurs(config, methode="lstsq_simplexe", n_simulations=4, seed=42)
    assert (a.eqm_sans == b.eqm_sans).all()  # reproductible avec seed
    assert a.eqm_sans.shape == (config.M,)
    assert a.i_star == int(np.argmin(a.eqm_sans))
    assert (a.eqm_sans >= 0).all()
    with pytest.raises(ValueError, match="n_simulations"):
        monte_carlo_oracle_capteurs(config, n_simulations=0)
    with pytest.raises(ValueError, match="inconnue"):
        monte_carlo_oracle_capteurs(config, methode="bidon", n_simulations=2)


def test_cli_oracle_affiche_classement(capsys):
    rc = main(["--oracle", "3", "--M", "6"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Classement ORACLE des 6 capteurs" in out
    assert "i* recommandé" in out


def test_courbe_bcr_et_variance_glouton():
    from sdas.experiments import courbe_bcr_et_variance_glouton
    from sdas.simulation import sample_H

    config = SimulationConfig(P=3, M=6)
    H = sample_H(config, np.random.default_rng(0))
    pts_bcr, pts_stats, alpha_fixe = courbe_bcr_et_variance_glouton(
        H, critere="h_r", n_bruits=4, seed=42
    )
    _, pts_stats2, _ = courbe_bcr_et_variance_glouton(H, critere="h_r", n_bruits=4, seed=42)
    assert [m for m, _ in pts_bcr] == [6, 5, 4, 3]  # de M à P
    assert [m for m, _ in pts_stats] == [6, 5, 4, 3]
    assert np.allclose(alpha_fixe, np.full(3, 1 / 3))  # alpha_reel fixé
    for (_, d1), (_, d2) in zip(pts_stats, pts_stats2, strict=True):  # reproductible
        assert d1 == d2
    for _, d in pts_stats:
        assert set(d) == {"lstsq", "emv_newton"}
        for m in d:
            assert set(d[m]) == {"var", "se_var", "biais"}
            assert d[m]["var"] >= -1e-12 and d[m]["se_var"] >= 0 and d[m]["biais"] >= 0
    with pytest.raises(ValueError, match="n_bruits"):
        courbe_bcr_et_variance_glouton(H, n_bruits=0)


def test_stats_reproductible_et_coherent():
    from sdas.experiments import monte_carlo_stats

    config = SimulationConfig(P=3, M=8)
    a = monte_carlo_stats(config, methodes=("lstsq", "emv_newton"), n_simulations=5, seed=42)
    b = monte_carlo_stats(config, methodes=("lstsq", "emv_newton"), n_simulations=5, seed=42)
    assert a.methodes == ("lstsq", "emv_newton")
    assert np.allclose(a.alpha_reel, np.full(3, 1 / 3))  # alpha_reel fixé
    for m in a.methodes:
        assert (a.esperance[m] == b.esperance[m]).all()
        assert (a.variance[m] == b.variance[m]).all()
        assert a.esperance[m].shape == (3,)
        assert (a.variance[m] >= -1e-12).all()
    assert a.bcr_moyenne.shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(a.bcr_moyenne) > 0)  # BCR définie positive
    with pytest.raises(ValueError, match="n_simulations"):
        monte_carlo_stats(config, n_simulations=0)
    with pytest.raises(ValueError, match="inconnues"):
        monte_carlo_stats(config, methodes=["bidon"], n_simulations=2)


def test_cli_stats_produit_tableau_et_png_avec_noms(tmp_path, capsys):
    png = tmp_path / "stats.png"
    rc = main(["--stats", "5", "--M", "6", "--png", str(png)])
    assert rc == 0
    assert png.exists() and png.stat().st_size > 0
    out = capsys.readouterr().out
    assert "Statistiques des estimateurs sur 5 simulations" in out
    # noms d'affichage donnés par l'utilisateur dans le tableau
    assert "MCO (moindres carrés)" in out
    assert "EMV Newton-Raphson (init. MCO)" in out
    assert "Figure sauvegardée dans" in out
