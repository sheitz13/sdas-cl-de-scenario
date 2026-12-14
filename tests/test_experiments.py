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


def test_methodes_comparaison_par_defaut():
    assert set(METHODES_COMPARAISON) == {"lstsq", "lstsq_simplexe", "emv_newton", "mcnl", "map"}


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
    assert "emv_newton" in out and "mcnl" in out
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
