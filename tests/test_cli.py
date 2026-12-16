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
    # le tableau imprime un point par taille de M à P, pour les deux trace(BCR)
    assert "capteurs restants | trace(BCR) alpha = 1/P | trace(BCR) alpha_reel" in out
    assert "Figure sauvegardée dans" in out


def test_courbe_glouton_affiche_les_deux_bcr(tmp_path, capsys):
    """Par défaut, le tableau glouton compare BCR alpha = 1/P et BCR alpha_reel."""
    png = tmp_path / "c.png"
    rc = main(["--P", "3", "--M", "6", "--courbe-glouton", "--var-mc", "5", "--png", str(png)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "| trace(BCR) alpha = 1/P |" in out
    assert "| trace(BCR) alpha_reel" in out


def test_courbes_filtre_les_courbes_affichees(tmp_path, capsys):
    """--courbes bcr_1p n'affiche que la BCR alpha = 1/P (pas la courbe alpha_reel)."""
    png = tmp_path / "c.png"
    rc = main(
        ["--P", "3", "--M", "6", "--courbe-glouton", "--courbes", "bcr_1p", "--png", str(png)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "| trace(BCR) alpha = 1/P" in out
    assert "| trace(BCR) alpha_reel" not in out  # colonne filtrée hors du tableau
    with pytest.raises(SystemExit, match="--courbes invalide"):
        main(["--P", "3", "--M", "6", "--courbe-glouton", "--courbes", "bidon"])


def test_graphe_bcr_ne_contient_que_les_2_bcr():
    """Graphe 'courbe' = seulement les 2 BCR (1 axe) ; graphe 'var' = variances
    + BCR alpha = 1/P en référence (axe droit) pour lire Var >= BCR."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sdas.cli import (
        COULEUR_BCR_1P,
        COULEUR_BCR_REEL,
        COURBES_GLOUTON,
        LABEL_BCR_1P,
        LABEL_BCR_REEL,
        _tracer_courbes_bcr_glouton,
        _tracer_var_glouton,
    )
    from sdas.config import SimulationConfig
    from sdas.experiments import courbe_bcr_et_variance_glouton
    from sdas.simulation import sample_H

    H = sample_H(SimulationConfig(P=3, M=6), np.random.default_rng(0))
    alpha_reel = np.array([0.5, 0.3, 0.2])
    pts, pts_reel, pts_stats = courbe_bcr_et_variance_glouton(
        H, n_bruits=4, seed=0, alpha_reel=alpha_reel
    )
    # graphe 1 : que les 2 courbes trace(BCR), un seul axe (pas de var superposée)
    fig = _tracer_courbes_bcr_glouton(pts, "h_r", bcr_reel_points=pts_reel, courbes=COURBES_GLOUTON)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels == [f"{LABEL_BCR_1P} — trace(BCR)", f"{LABEL_BCR_REEL} — trace(BCR)"]
    assert fig.axes[0].get_ylabel() == "trace(BCR)"
    assert len(fig.axes) == 1
    couleur_bcr1p_graphe1 = fig.axes[0].lines[0].get_color()
    assert couleur_bcr1p_graphe1 == COULEUR_BCR_1P
    assert fig.axes[0].lines[1].get_color() == COULEUR_BCR_REEL  # courbe alpha_reel (graphe 1)
    # titre allégé : pas de mention "glouton" ni "alpha fixé" dans les titres
    assert "glouton" not in fig.axes[0].get_title()
    assert "alpha fix" not in fig.axes[0].get_title()
    plt.close(fig)

    # graphe 2 : variances (à alpha_reel) + les 2 trace(BCR) (1/P plein, alpha_reel
    # pointillé = borne stricte), UN SEUL axe
    fig = _tracer_var_glouton(
        pts_stats, bcr_trace_points=pts, bcr_reel_trace_points=pts_reel, note="\n(30 tirages)"
    )
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert len(labels) == 4  # 2 variances + 2 BCR (trace)
    assert sum(lbl.startswith("trace(Cov) ± σ/√N") for lbl in labels) == 2
    assert f"{LABEL_BCR_1P} — trace(BCR)" in labels  # même label que le graphe 1
    assert f"{LABEL_BCR_REEL} — trace(BCR)" in labels  # borne stricte, présente ici
    assert len(fig.axes) == 1  # plus de twinx : tout sur le même axe (éq. (14))
    titre = fig.axes[0].get_title()
    assert "glouton" not in titre and "alpha fix" not in titre
    assert "alpha_reel" in titre  # la variance est mesurée à alpha_reel
    assert "alpha = 1/P" in titre  # la BCR est évaluée en alpha = 1/P
    # même couleur que sur le graphe 1 pour la BCR alpha = 1/P, mêmes données (trace(BCR))
    ligne_bcr = [ln for ln in fig.axes[0].lines if ln.get_color() == COULEUR_BCR_1P]
    assert len(ligne_bcr) == 1
    assert ligne_bcr[0].get_color() == couleur_bcr1p_graphe1 == COULEUR_BCR_1P
    assert np.allclose(ligne_bcr[0].get_ydata(), [v for _, v in pts][::-1])
    plt.close(fig)


def test_var_mc_produit_un_graphe_var_separe(tmp_path, capsys):
    """--var-mc > 0 produit TROIS PNG : g-courbe.png (BCR), g-var.png, g-biais.png."""
    png = tmp_path / "g.png"
    rc = main(["--P", "3", "--M", "6", "--courbe-glouton", "--var-mc", "4", "--png", str(png)])
    assert rc == 0
    assert (tmp_path / "g-courbe.png").exists()
    assert (tmp_path / "g-var.png").exists()
    assert (tmp_path / "g-biais.png").exists()


def test_graphe_biais_newton_avec_1sigma():
    """Graphe 'biais' : biais de l'EMV Newton vs nb de capteurs, ± 1σ (se_biais)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sdas.cli import _tracer_biais_glouton
    from sdas.config import SimulationConfig
    from sdas.experiments import courbe_bcr_et_variance_glouton
    from sdas.simulation import sample_H

    H = sample_H(SimulationConfig(P=3, M=6), np.random.default_rng(0))
    alpha_reel = np.array([0.5, 0.3, 0.2])
    _, _, pts_stats = courbe_bcr_et_variance_glouton(H, n_bruits=4, seed=0, alpha_reel=alpha_reel)
    fig = _tracer_biais_glouton(pts_stats, methode="emv_newton", n_bruits=4)
    assert len(fig.axes) == 1  # un seul axe
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert len(labels) == 2  # biais ± 1σ + plancher Monte-Carlo
    assert any("EMV Newton" in lbl and "± 1σ" in lbl for lbl in labels)
    assert any("plancher MC" in lbl for lbl in labels)
    cont = fig.axes[0].containers[0]  # ErrorbarContainer de la courbe de biais
    ligne = cont.lines[0]  # courbe (biais)
    assert np.allclose(ligne.get_ydata(), [p[1]["emv_newton"]["biais"] for p in pts_stats][::-1])
    # barres d'erreur verticales = ± se_biais (1σ) : segments [(x, y-se), (x, y+se)]
    barcols = cont.lines[2][0]  # tuple de LineCollection -> barres verticales
    se_tracee = np.array([(s[1][1] - s[0][1]) / 2 for s in barcols.get_segments()])
    assert np.allclose(se_tracee, [p[1]["emv_newton"]["se_biais"] for p in pts_stats][::-1])
    # plancher MC = sqrt(var/K) tracé en pointillé
    plancher = [ln for ln in fig.axes[0].lines if ln.get_linestyle() == "--"]
    assert len(plancher) == 1
    var_k = [p[1]["emv_newton"]["var"] for p in pts_stats][::-1]
    assert np.allclose(plancher[0].get_ydata(), np.sqrt(np.asarray(var_k) / 4))
    plt.close(fig)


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
