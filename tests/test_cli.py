"""Tests de la ligne de commande (options --courbe-glouton / --courbe-bcr)."""

import numpy as np
import pytest

from sdas.cli import main, parse_args


def test_courbe_glouton_produit_un_png(tmp_path, capsys):
    png = tmp_path / "courbe.png"
    rc = main(["--P", "3", "--M", "6", "--courbe-glouton", "--png", str(png)])
    assert rc == 0
    assert png.exists() and png.stat().st_size > 0
    out = capsys.readouterr().out
    # le tableau imprime un point par taille de M à P
    assert "capteurs restants | critère" in out
    assert "Figure sauvegardée dans" in out


def test_courbe_glouton_points_de_m_a_p(tmp_path, capsys):
    from sdas.capteurs import courbe_bcr_gloutonne
    from sdas.config import SimulationConfig
    from sdas.simulation import simulate

    data = simulate(SimulationConfig(P=3, M=7), rng=np.random.default_rng(0))
    points = courbe_bcr_gloutonne(data.H, data.h_r, critere="trace")
    assert [m for m, _ in points] == [7, 6, 5, 4, 3]


def test_courbe_bcr_refuse_m_trop_grand(capsys):
    with pytest.raises(SystemExit, match="--courbe-glouton"):
        main(["--P", "10", "--M", "100", "--courbe-bcr", "--png", "/tmp/x.png"])


def test_parse_args_courbe_glouton():
    args = parse_args(["--courbe-glouton", "--critere", "trace"])
    assert args.courbe_glouton is True
    assert args.courbe_bcr is False
    assert args.critere == "trace"


def test_sortie_affiche_les_deux_estimateurs_et_bornes(capsys):
    rc = main(["--M", "6"])
    assert rc == 0
    out = capsys.readouterr().out
    # les deux estimateurs du TP avec leur erreur
    assert "MCO (moindres carrés)" in out
    assert "EMV Newton-Raphson (init. MCO)" in out
    assert out.count("alpha_estime") == 2
    assert out.count("|erreur|") == 2
    # explications des bornes
    assert "écart-type minimal de alpha_p" in out and "éq. (14)" in out
    assert "trace(BCR contrainte simplexe, eq. (15))" in out


def test_sortie_affiche_les_deux_bcr(capsys):
    """Le run par défaut affiche la BCR au vrai alpha ET la BCR alpha = 1/P."""
    rc = main(["--M", "6"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "BCR avec alpha_reel" in out
    assert "BCR avec alpha = 1/P" in out
    # côte à côte, alpha_reel d'abord
    assert out.index("BCR avec alpha_reel") < out.index("BCR avec alpha = 1/P")


def test_bcr_alpha_1p_ne_depend_que_de_H():
    """La BCR « alpha = 1/P » = cramer_rao_bound(H, H @ (1/P)) ne dépend que de H."""
    from sdas.config import SimulationConfig
    from sdas.model import cramer_rao_bound
    from sdas.simulation import simulate

    config = SimulationConfig(P=4, M=8)
    data = simulate(config, rng=np.random.default_rng(0))
    H = data.H
    h_r0 = H @ np.full(4, 1.0 / 4)
    # alpha uniforme -> h_r0 = moyenne des colonnes de H
    assert np.allclose(h_r0, H.mean(axis=1))
    bcr0 = cramer_rao_bound(H, h_r0)
    # reproductible : même H, même point alpha = 1/P -> même BCR
    assert np.allclose(bcr0, cramer_rao_bound(H, H @ np.full(4, 0.25)))
    # et en général différente de la BCR au vrai alpha (h_r = H @ alpha_reel)
    assert not np.allclose(bcr0, cramer_rao_bound(H, data.h_r))
