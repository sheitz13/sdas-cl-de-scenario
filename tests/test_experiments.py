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
    assert "±σ/√N" in out  # le tableau texte utilise σ/√N (et plus "±std")
    assert "Figure sauvegardée dans" in out


def test_graphe_comparaison_labels_sigma_et_titres_simples():
    """Graphe --comparer : barres ± σ/√N (et plus 'se'), titres simplifiés."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sdas.cli import tracer_barres_comparaison
    from sdas.experiments import comparer_methodes

    config = SimulationConfig(P=3, M=6)
    comp = comparer_methodes(config, methodes=("lstsq", "emv_newton"), n_simulations=5, seed=42)
    fig = tracer_barres_comparaison(comp)
    titres = [ax.get_title() for ax in fig.axes]
    assert len(fig.axes) == 2  # 2 panneaux : norme du vecteur biais + Var vs BCR
    assert "Norme du vecteur de biais" in titres[0] and "3 composantes" in titres[0]
    assert titres[1] == "Variance vs BCR"
    assert fig._suptitle.get_text() == "Estimateurs vs BCR — 5 sims (P=3, M=6)"
    labels = [t.get_text() for ax in fig.axes for t in ax.get_legend().get_texts()]
    assert "||biais|| ± σ/√N" in labels  # panneau 1 : norme EXPLICITE du vecteur de biais
    assert any(lbl.startswith("Var ± σ/√N") for lbl in labels)
    assert not any("se" in lbl for lbl in labels)  # plus de « se » dans les légendes
    plt.close(fig)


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
    alpha_reel = np.array([0.5, 0.3, 0.2])
    pts_bcr, pts_bcr_reel, pts_stats = courbe_bcr_et_variance_glouton(
        H, critere="h_r", n_bruits=4, seed=42, alpha_reel=alpha_reel
    )
    _, _, pts_stats2 = courbe_bcr_et_variance_glouton(
        H, critere="h_r", n_bruits=4, seed=42, alpha_reel=alpha_reel
    )
    assert [m for m, _ in pts_bcr] == [6, 5, 4, 3]  # de M à P
    assert [m for m, _ in pts_stats] == [6, 5, 4, 3]
    # points_bcr = trace(BCR) alpha = 1/P : >= 0, croissant vers m = P
    assert all(v >= 0 for _, v in pts_bcr)
    assert pts_bcr[-1][1] > pts_bcr[0][1]
    # courbe BCR alpha_reel sur le MÊME chemin : mêmes m, valeurs en général différentes
    assert [m for m, _ in pts_bcr_reel] == [6, 5, 4, 3]
    assert any(
        not np.isclose(v1, v2) for (_, v1), (_, v2) in zip(pts_bcr, pts_bcr_reel, strict=True)
    )
    for (_, d1), (_, d2) in zip(pts_stats, pts_stats2, strict=True):  # reproductible
        assert d1 == d2
    for _, d in pts_stats:
        assert set(d) == {"lstsq", "emv_newton"}
        for m in d:
            assert set(d[m]) == {"var", "se_var", "biais", "se_biais"}
            assert d[m]["var"] >= -1e-12 and d[m]["se_var"] >= 0
            assert d[m]["biais"] >= 0 and d[m]["se_biais"] >= 0
    # la variance/biais sont mesurés à alpha_reel : changer alpha_reel change le biais
    _, _, ps_autre = courbe_bcr_et_variance_glouton(
        H, critere="h_r", n_bruits=4, seed=42, alpha_reel=np.full(3, 1 / 3)
    )
    biais1 = [d["lstsq"]["biais"] for _, d in pts_stats]
    biais2 = [d["lstsq"]["biais"] for _, d in ps_autre]
    assert any(not np.isclose(b1, b2) for b1, b2 in zip(biais1, biais2, strict=True))
    # n_bruits = 0 -> pas de stats, alpha_reel non requis ; pas de courbe BCR réelle
    p, pr, ps = courbe_bcr_et_variance_glouton(H, n_bruits=0)
    assert ps is None and pr is None and [m for m, _ in p] == [6, 5, 4, 3]
    # alpha_reel REQUIS pour mesurer la variance empirique
    with pytest.raises(ValueError, match="alpha_reel"):
        courbe_bcr_et_variance_glouton(H, n_bruits=4)
    with pytest.raises(ValueError, match="n_bruits"):
        courbe_bcr_et_variance_glouton(H, n_bruits=-1)


def test_histogramme_bcr_alpha():
    """Histogramme trace(BCR) à m fixés : sous-ensemble du chemin glouton, reproductible."""
    from sdas.capteurs import chemin_glouton, valeur_critere
    from sdas.experiments import histogramme_bcr_alpha
    from sdas.model import cramer_rao_bound
    from sdas.simulation import sample_H

    config = SimulationConfig(P=3, M=8)
    H = sample_H(config, np.random.default_rng(0))
    alpha_1p = np.full(3, 1.0 / 3)
    hist = histogramme_bcr_alpha(H, critere="h_r", m=5, dirichlet_alpha=1.0, n_tirages=50, seed=42)
    hist2 = histogramme_bcr_alpha(H, m=5, n_tirages=50, seed=42)
    assert hist.sous_ensemble == hist2.sous_ensemble
    assert np.array_equal(hist.valeurs, hist2.valeurs)  # reproductible avec seed
    # sous-ensemble = celui du chemin glouton (piloté par alpha = 1/P) à m = 5
    chemin = chemin_glouton(H, H @ alpha_1p, critere="h_r")
    assert hist.sous_ensemble == chemin[8 - 5]
    # référence = trace(BCR) au point alpha = 1/P sur ce sous-ensemble
    S = np.asarray(hist.sous_ensemble)
    ref = valeur_critere(H, cramer_rao_bound(H[S], (H @ alpha_1p)[S]), "trace")
    assert np.isclose(hist.bcr_1p, ref)
    assert hist.valeurs.shape == (50,)
    assert (hist.valeurs > 0).all()
    assert hist.n_tirages == 50 and hist.m == 5
    with pytest.raises(ValueError, match="n_tirages"):
        histogramme_bcr_alpha(H, n_tirages=0)
    with pytest.raises(ValueError, match="m="):
        histogramme_bcr_alpha(H, m=2)  # m < P


def test_cli_hist_produit_png_et_tableau(tmp_path, capsys):
    """--hist N --hist-m M : PNG histogramme + tableau texte avec la référence 1/P."""
    png = tmp_path / "histo.png"
    rc = main(["--P", "3", "--M", "8", "--hist", "50", "--hist-m", "5", "--png", str(png)])
    assert rc == 0
    assert png.exists() and png.stat().st_size > 0
    out = capsys.readouterr().out
    assert "Histogramme trace(BCR) à m=5 capteurs" in out
    assert "référence alpha = 1/P" in out
    assert "fraction de tirages > référence" in out
    assert "Figure sauvegardée dans" in out
    with pytest.raises(SystemExit, match="m="):
        main(["--P", "3", "--M", "8", "--hist", "10", "--hist-m", "2"])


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
