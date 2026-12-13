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
    assert "Courbe sauvegardée dans" in out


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
