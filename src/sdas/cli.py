"""Point d'entrée en ligne de commande.

Exemples :
    uv run sdas --P 4 --M 12 --beta 5
    uv run sdas --P 4 --M 12 --beta 5 --mc 200            # CRLB moyennée sur 200 simulations
    uv run sdas --P 3 --M 10 --capteurs                   # classement des capteurs à retirer
    uv run sdas --P 3 --M 10 --retirer 3 --critere trace  # retrait glouton de 3 capteurs
    uv run sdas --P 10 --M 100 --courbe-glouton           # courbe BCR gloutonne (M -> P)
    uv run sdas --P 3 --M 10 --courbe-bcr                 # courbe BCR exhaustive (M petit)
    uv run sdas --config mon_config.toml                  # tout configurer via un fichier TOML

Aucune graine n'est fixée : chaque exécution produit de nouveaux tirages.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sdas.capteurs import (
    CRITERES,
    classement_capteurs,
    courbe_bcr_exhaustive,
    courbe_bcr_gloutonne,
    retrait_glouton,
)
from sdas.config import CLES_REQUISES, CONFIG_DEFAUT, SimulationConfig, charger_config
from sdas.estimation import estimate, nom_affichage
from sdas.experiments import (
    METHODES_COMPARAISON,
    ComparaisonMethodes,
    StatsMonteCarlo,
    comparer_methodes,
    courbe_bcr_et_variance_glouton,
    monte_carlo_crlb,
    monte_carlo_oracle_capteurs,
    monte_carlo_stats,
)
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint, fisher_information
from sdas.simulation import simulate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sdas",
        description=(
            "Simule des mesures de capteurs, estime les coefficients de mélange "
            "et calcule la borne de Cramér-Rao (cf. probleme.md). "
            "Toutes les valeurs viennent du fichier de config "
            f"({CONFIG_DEFAUT} chargé automatiquement, ou --config CHEMIN) ; "
            "les options CLI ne font que surcharger le fichier. "
            "Chaque exécution produit de nouveaux tirages aléatoires."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=argparse.SUPPRESS,
        metavar="CHEMIN",
        help=f"fichier TOML de config (défaut : {CONFIG_DEFAUT} à la racine s'il existe)",
    )
    parser.add_argument(
        "--P", type=int, default=argparse.SUPPRESS, help="nb de scénarios (défaut: 3)"
    )
    parser.add_argument(
        "--M", type=int, default=argparse.SUPPRESS, help="nb de capteurs (défaut: 10)"
    )
    parser.add_argument(
        "--beta", type=float, default=argparse.SUPPRESS, help="dispersion V = U**beta (défaut: 2.0)"
    )
    parser.add_argument(
        "--modele",
        type=int,
        default=argparse.SUPPRESS,
        choices=[1],
        help="loi de alpha_reel sur le simplexe (défaut: 1 = uniforme, Dirichlet)",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=float,
        default=argparse.SUPPRESS,
        help="concentration de la Dirichlet de alpha_reel (défaut: 1 = uniforme)",
    )
    parser.add_argument(
        "--h0",
        type=float,
        default=argparse.SUPPRESS,
        help="échelle h0 des capteurs (éq. (1) du PDF), appliquée à tous (défaut: 1)",
    )
    parser.add_argument(
        "--methode",
        type=str,
        default=argparse.SUPPRESS,
        help="méthode d'estimation : lstsq (éq. 5), lstsq_simplexe (défaut), emv_newton "
        "(éq. 6-9), mcnl (éq. 10), map (éq. 11)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=argparse.SUPPRESS,
        help="a priori Dirichlet pour --methode map (défaut: 2.0)",
    )
    parser.add_argument(
        "--mc",
        type=int,
        default=argparse.SUPPRESS,
        metavar="N",
        help="moyenne la CRLB sur N simulations Monte-Carlo (défaut: 0 = désactivé)",
    )
    parser.add_argument(
        "--capteurs",
        action="store_true",
        default=argparse.SUPPRESS,
        help="affiche le classement des capteurs à retirer (i* recommandé)",
    )
    parser.add_argument(
        "--retirer",
        type=int,
        default=argparse.SUPPRESS,
        metavar="K",
        help="retrait glouton de K capteurs + BCR après retrait (défaut: 0)",
    )
    parser.add_argument(
        "--critere",
        type=str,
        default=argparse.SUPPRESS,
        choices=list(CRITERES),
        help="critère de sélection du capteur à retirer (tous à minimiser) : "
        "'h_r' = I-optimalité, variance de prédiction de h_r (défaut) ; 'trace' = "
        "A-optimalité, EQM sur alpha = trace(BCR) ; 'det' = D-optimalité, log det(BCR) ; "
        "'lambda_max' = E-optimalité, pire valeur propre de BCR",
    )
    parser.add_argument(
        "--courbe-bcr",
        action="store_true",
        default=argparse.SUPPRESS,
        help="courbe BCR exhaustive, toutes les possibilités (coût ~2^M : refusé si M > 18)",
    )
    parser.add_argument(
        "--courbe-glouton",
        action="store_true",
        default=argparse.SUPPRESS,
        help="courbe BCR le long du retrait glouton, de M à P (coût ~M^2/2, tout M)",
    )
    parser.add_argument(
        "--comparer",
        type=int,
        nargs="?",
        const=200,
        default=argparse.SUPPRESS,
        metavar="N",
        help="compare les estimateurs sur N simulations Monte-Carlo (défaut si flag seul: 200) : "
        "EQM empirique par méthode vs trace(BCR) (éq. (14)) et trace(BCR contrainte) (éq. (16))",
    )
    parser.add_argument(
        "--oracle",
        type=int,
        default=argparse.SUPPRESS,
        metavar="N",
        help="classement ORACLE des capteurs : sur N simulations Monte-Carlo, EQM "
        "empirique de l'estimateur (--methode) sans chaque capteur (vérité terrain "
        "du retrait, intègre le bruit) ; coût N x M estimations (défaut: 0 = off)",
    )
    parser.add_argument(
        "--stats",
        type=int,
        nargs="?",
        const=200,
        default=argparse.SUPPRESS,
        metavar="N",
        help="statistiques Monte-Carlo des estimateurs MCO et EMV Newton (alpha_reel "
        "fixé = 1/P, seuls H et x varient) : E[alpha_hat], Var(alpha_hat) par composante, "
        "comparées à E[BCR] (éq. (14) : Var >= BCR_pp) ; tableau + barres Var vs BCR "
        "(défaut si flag seul : 200 simulations)",
    )
    parser.add_argument(
        "--var-mc",
        type=int,
        default=argparse.SUPPRESS,
        metavar="K",
        help="avec --courbe-glouton : ajoute sur le meme graphe la variance empirique "
        "des estimateurs (MCO, EMV Newton) en fonction du nb de capteurs restants, "
        "calculee le long du seul chemin glouton avec K tirages de bruit par etape "
        "(cout (M-P+1) x K x 2 estimations) ; defaut dans config.toml",
    )
    parser.add_argument(
        "--methodes",
        type=str,
        default=argparse.SUPPRESS,
        metavar="LISTE",
        help="méthodes à comparer avec --comparer, séparées par des virgules "
        "(défaut: lstsq,emv_newton = MCO + EMV Newton)",
    )
    parser.add_argument(
        "--png",
        type=str,
        default=argparse.SUPPRESS,
        metavar="CHEMIN",
        help="sauvegarde le graphique dans ce PNG (défaut si --fenetre absent)",
    )
    parser.add_argument(
        "--fenetre",
        action="store_true",
        default=argparse.SUPPRESS,
        help="ouvre les graphiques dans des fenêtres matplotlib (machine avec écran) ; "
        "toutes les figures sont affichées en même temps à la fin",
    )
    parser.add_argument(
        "--no-fenetre",
        action="store_false",
        dest="fenetre",
        default=argparse.SUPPRESS,
        help="force la sortie PNG même si fenetre = true dans le fichier de config "
        "(utile en SSH / sans écran)",
    )
    args = parser.parse_args(argv)

    # Le fichier de config est la SEULE source de valeurs (pas de défaut dans le
    # code) ; les options CLI passées explicitement le surchargent.
    chemin = getattr(args, "config", None)
    if chemin is None:
        if not Path(CONFIG_DEFAUT).exists():
            parser.error(
                f"aucun fichier de configuration trouvé : créez {CONFIG_DEFAUT} "
                "(cf. celui fourni à la racine du projet) ou passez --config CHEMIN"
            )
        chemin = CONFIG_DEFAUT
    fichier = charger_config(chemin)
    manquantes = [c for c in CLES_REQUISES if c not in fichier]
    if manquantes:
        parser.error(
            f"clés manquantes dans {chemin} : {manquantes} "
            f"(copiez le {CONFIG_DEFAUT} fourni à la racine du projet)"
        )
    args = argparse.Namespace(**{**fichier, **vars(args)})
    args.config = chemin
    if not args.png:
        args.png = None
    if args.critere not in CRITERES:
        parser.error(f"critère invalide : {args.critere!r} (attendu : {CRITERES})")
    if args.modele not in (1,):
        parser.error(f"modele invalide : {args.modele!r} (attendu : 1)")
    return args


def _choisir_backend(fenetre: bool) -> None:
    """Backend Agg (sans écran, fiable) sauf si on demande une fenêtre interactive."""
    import matplotlib

    if not fenetre:
        matplotlib.use("Agg")


def _sauvegarder_figure(fig, png: str) -> None:
    """Sauvegarde la figure dans le fichier PNG `png` (répertoire créé si besoin)."""
    import matplotlib.pyplot as plt

    chemin = Path(png)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardée dans : {chemin.resolve()}")


def _afficher_courbes(
    courbes: list[tuple[list[int], list[float], str, dict]],
    critere: str,
    fenetre: bool,
    titre: str,
):
    """Trace les courbes (m, valeur) sur une nouvelle figure (échelle linéaire sur y).

    `courbes` : liste de (ms, vs, label, kwargs pour ax.plot), ms croissant.
    Retourne la figure (matplotlib) : c'est l'appelant qui décide de la
    sauvegarder (PNG) ou de l'afficher (fenêtre, toutes les figures d'un coup).
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for ms, vs, label, kwargs in courbes:
        kwargs = {"marker": "o", **kwargs}  # marker par défaut, surchargeable
        ax.plot(ms, vs, label=label, **kwargs)
    ms0, vs0 = courbes[0][0], courbes[0][1]
    pas = max(1, len(ms0) // 12)  # n'annoter qu'un point sur N si la courbe est dense
    for m, v in list(zip(ms0, vs0, strict=True))[::pas]:
        ax.annotate(
            f"{v:.3g}",
            (m, v),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )
    ax.set_yscale("linear")
    ax.set_xlabel("nombre de capteurs restants")
    ax.set_ylabel(f"critère ({critere})")
    ax.set_title(titre)
    ax.grid(True, alpha=0.3, which="major")
    ax.legend()
    fig.tight_layout()
    return fig


def tracer_courbe_bcr(H: np.ndarray, h_r: np.ndarray, critere: str, fenetre: bool = False):
    """Explore toutes les possibilités de retrait et trace la courbe du critère.

    Pour chaque nombre de capteurs restants m (de M à P), calcule le critère
    minimal atteignable sur tous les sous-ensembles de m capteurs (courbe
    pleine), ainsi que le critère le long du retrait glouton (pointillé),
    imprime le tableau et retourne la figure.
    """
    points = courbe_bcr_exhaustive(H, h_r, critere=critere)
    points_glouton = courbe_bcr_gloutonne(H, h_r, critere=critere)

    print(f"\nCourbe BCR exhaustive (critère = {critere}, min sur tous les sous-ensembles) :")
    print("  capteurs restants | critère minimal | critère glouton")
    glouton_par_m = dict(points_glouton)
    for m, v in points:
        print(f"  {m:17d} | {v:.6f} | {glouton_par_m[m]:.6f}")

    ms = [m for m, _ in points][::-1]  # croissant pour la lisibilité (P -> M)
    vs = [v for _, v in points][::-1]
    mg = [m for m, _ in points_glouton][::-1]
    vg = [v for _, v in points_glouton][::-1]
    return _afficher_courbes(
        [
            (ms, vs, "min sur toutes les possibilités", {"color": "tab:blue"}),
            (mg, vg, "retrait glouton", {"color": "tab:orange", "linestyle": "--", "marker": "s"}),
        ],
        critere,
        fenetre,
        "BCR en fonction du nombre de capteurs\n(min exhaustif vs retrait glouton)",
    )


def tracer_courbe_glouton(H: np.ndarray, h_r: np.ndarray, critere: str, fenetre: bool = False):
    """Trace la courbe du critère BCR le long du retrait glouton (de M à P)."""
    points = courbe_bcr_gloutonne(H, h_r, critere=critere)
    return _tracer_courbe_glouton_points(points, critere, fenetre=fenetre)


def _tracer_courbe_glouton_points(
    points: list[tuple[int, float]],
    critere: str,
    fenetre: bool = False,
    stats_points: list[tuple[int, dict[str, dict[str, float]]]] | None = None,
    note: str = "",
):
    """Trace la courbe BCR glouton, plus éventuellement la variance empirique
    des estimateurs ± son erreur standard (axe y droit, pointillés) si
    `stats_points` est fourni : (m, {méthode: {"var", "se_var", "biais"}})."""
    print(f"\nCourbe BCR le long du retrait glouton (critère = {critere}) :")
    print("  capteurs restants | critère")
    for m, v in points:
        print(f"  {m:17d} | {v:.6f}")

    ms = [m for m, _ in points][::-1]  # croissant pour la lisibilité (P -> M)
    vs = [v for _, v in points][::-1]
    fig = _afficher_courbes(
        [(ms, vs, "critère BCR (retrait glouton)", {"color": "tab:orange"})],
        critere,
        fenetre,
        f"BCR en fonction du nombre de capteurs\n(retrait glouton){note}",
    )

    if stats_points:
        ax = fig.axes[0]
        ax2 = ax.twinx()  # axe droit pour les variances (ordres de grandeur differents)
        couleurs = ["tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive"]
        for j, m in enumerate(stats_points[0][1]):
            mv = [p[0] for p in stats_points][::-1]
            vv = [p[1][m]["var"] for p in stats_points][::-1]
            ee = [p[1][m]["se_var"] for p in stats_points][::-1]
            ax2.errorbar(
                mv,
                vv,
                yerr=ee,
                marker="^",
                linestyle=":",
                capsize=3,
                color=couleurs[j % len(couleurs)],
                label=f"Var ± se — {nom_affichage(m)} (axe droit)",
            )
        ax2.set_ylabel("variance empirique de l'estimateur ± se (axe droit)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8)
        fig.tight_layout()  # refait apres le twinx pour ne pas couper l'axe droit
    return fig


def tracer_barres_comparaison(comp: ComparaisonMethodes, fenetre: bool = False):
    """Deux panneaux par estimateur : biais, puis variance empirique vs BCR.

    Panneau gauche : ||biais|| = ||E[alpha_estime - alpha_reel]|| par estimateur,
    ± erreur standard Monte-Carlo se = sqrt(Var(err)/N). Biais nul ->
    estimateur sans biais -> on peut se référer à la BCR (éq. (13)-(14)).
    Panneau droit : variance totale de l'erreur ± se = std(EQM)/sqrt(N),
    comparée aux lignes trace(BCR) (éq. (14)) et trace(BCR contrainte) (éq. (16)).
    Échelle linéaire. Retourne la figure.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    x = np.arange(len(comp.methodes))
    noms = [nom_affichage(m) for m in comp.methodes]
    var_tot = np.array([float(np.sum(comp.variance_err[m])) for m in comp.methodes])
    biais_norm = np.array([float(np.linalg.norm(comp.biais[m])) for m in comp.methodes])
    # erreurs standard Monte-Carlo : se(biais_hat) = sqrt(Var(err)/N), se(var) = std(EQM)/sqrt(N)
    se_biais = np.sqrt(var_tot / comp.n_simulations)
    se_var = comp.eqm_std / np.sqrt(comp.n_simulations)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # panneau 1 : biais de l'estimateur (0 = sans biais -> BCR pertinente), ± se
    ax1.bar(
        x,
        biais_norm,
        yerr=se_biais,
        capsize=4,
        color="tab:orange",
        alpha=0.85,
        label="||biais|| ± se (se = sqrt(Var(err)/N))",
    )
    ax1.axhline(0.0, color="black", linewidth=1)
    ax1.set_xticks(x, noms, rotation=20, ha="right")
    ax1.set_ylabel("||biais|| de l'estimateur")
    ax1.set_title("Biais (0 = sans biais -> BCR pertinente, éq. (13)-(14))")
    ax1.grid(True, alpha=0.3, which="major", axis="y")
    ax1.legend(fontsize=8)

    # panneau 2 : variance seule vs BCR (comparaison directe, éq. (14)), ± se
    ax2.bar(
        x,
        var_tot,
        yerr=se_var,
        capsize=4,
        color="tab:blue",
        alpha=0.85,
        label="Var empirique ± se (se = std(EQM)/sqrt(N))",
    )
    ax2.axhline(
        comp.trace_bcr,
        color="tab:red",
        linestyle="--",
        label=f"trace(BCR), éq. (14) = {comp.trace_bcr:.4g}",
    )
    ax2.axhline(
        comp.trace_bcr_cont,
        color="tab:green",
        linestyle=":",
        label=f"trace(BCR contrainte), éq. (16) = {comp.trace_bcr_cont:.4g}",
    )
    ax2.set_xticks(x, noms, rotation=20, ha="right")
    ax2.set_ylabel("variance totale de l'erreur")
    ax2.set_title("Variance empirique vs BCR")
    ax2.grid(True, alpha=0.3, which="major", axis="y")
    ax2.legend(fontsize=8)

    fig.suptitle(
        f"Comparaison des estimateurs — {comp.n_simulations} simulations "
        f"(P={comp.P}, M={comp.M}, gamma={comp.gamma})"
    )
    fig.tight_layout()
    return fig


def tracer_stats_estimateurs(stats: StatsMonteCarlo, fenetre: bool = False):
    """Barres de la variance empirique de chaque estimateur, par composante alpha_p,
    comparées à E[BCR_pp] (ligne rouge, éq. (14) : Var(alpha_hat_p) >= [BCR]_pp).

    alpha_reel est fixé : la variance mesurée est celle de l'estimateur.
    Échelle linéaire sur y. Retourne la figure.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(stats.P)
    largeur = 0.8 / len(stats.methodes)
    couleurs = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    for j, m in enumerate(stats.methodes):
        ax.bar(
            x - 0.4 + (j + 0.5) * largeur,
            stats.variance[m],
            width=largeur,
            color=couleurs[j % len(couleurs)],
            label=f"Var empirique — {nom_affichage(m)}",
        )
    bcr_diag = np.diag(stats.bcr_moyenne)
    ax.step(
        x,
        bcr_diag,
        where="mid",
        color="black",
        linewidth=2,
        label="E[BCR_pp], borne éq. (14)",
    )
    ax.set_xticks(x, [f"alpha_{p + 1}" for p in range(stats.P)])
    ax.set_yscale("linear")
    ax.set_xlabel("composante de alpha")
    ax.set_ylabel("variance")
    ax.set_title(
        f"Var empirique vs BCR — {stats.n_simulations} sims "
        f"(P={stats.P}, M={stats.M}, alpha_reel fixé = 1/P)"
    )
    ax.grid(True, alpha=0.3, which="major", axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _fmt_vecteur(v: np.ndarray, max_aff: int = 8, precision: int = 4) -> str:
    """Vecteur en une ligne, tronqué avec '...' s'il a plus de `max_aff` valeurs."""
    v = np.asarray(v)
    if v.size <= max_aff:
        return np.array2string(v, precision=precision)
    tete = np.array2string(v[:max_aff], precision=precision)
    return f"{tete[:-1]} ...]  ({v.size} valeurs)"


def _afficher_bcr(
    H: np.ndarray,
    h_r: np.ndarray,
    titre: str,
    crlb: np.ndarray | None = None,
    afficher_matrice: bool = True,
) -> None:
    """Affiche une BCR pour un `h_r` donné : matrice (si P <= 6), sd diag, traces.

    `uv run sdas` affiche deux BCR côte à côte : celle au vrai alpha
    (h_r = H @ alpha_reel) et celle indépendante de alpha, évaluée au point
    alpha = (1/P, ..., 1/P) — la BCR de référence de --stats pour comparer
    les estimateurs (éq. (13)-(16) du PDF).
    """
    if crlb is None:
        crlb = cramer_rao_bound(H, h_r)
    crlb_cont = cramer_rao_bound_contraint(H, h_r)
    print(f"\n--- {titre} ---")
    if afficher_matrice and H.shape[1] <= 6:
        print("CRLB = I^-1 =")
        print(np.array2string(crlb, precision=4))
    print(
        "écart-type minimal de alpha_p (sqrt diag BCR, éq. (14)) = "
        f"{_fmt_vecteur(np.sqrt(np.diag(crlb)), max_aff=12)}"
    )
    print("  -> borne Cramér-Rao par composante : Var(alpha_hat_p) >= [BCR]_pp")
    print(
        f"trace(BCR) = {np.trace(crlb):.6f}  |  "
        f"trace(BCR contrainte simplexe, eq. (15)) = {np.trace(crlb_cont):.6f}"
    )
    print("  -> bornes sur l'EQM totale : eq. (14) sans contrainte, eq. (16) avec sum alpha = 1")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = SimulationConfig(
        P=args.P,
        M=args.M,
        beta=args.beta,
        modele=args.modele,
        dirichlet_alpha=args.dirichlet_alpha,
        h0=args.h0,
    )
    data = simulate(config)

    a_reel = data.alpha_reel
    fisher = fisher_information(data.H, data.h_r)
    crlb = cramer_rao_bound(data.H, data.h_r)

    print(
        f"Configuration : P={config.P}, M={config.M}, beta={config.beta}, "
        f"modele={config.modele}, dirichlet_alpha={config.dirichlet_alpha}, h0={args.h0}"
    )
    if args.config:
        print(f"(fichier de config : {args.config})")
    print(f"h_r        = {_fmt_vecteur(data.h_r)}")
    print(f"x          = {_fmt_vecteur(data.x)}")
    print(f"alpha_reel = {_fmt_vecteur(a_reel, max_aff=12)} (somme = {a_reel.sum():.6f})")

    print("\nEstimation de alpha (2 estimateurs du TP) :")
    for m in ("lstsq", "emv_newton"):
        a = estimate(data.H, data.x, method=m, gamma=args.gamma)
        err = np.abs(a - a_reel)
        print(f"  {nom_affichage(m)} :")
        print(f"    alpha_estime = {_fmt_vecteur(a, max_aff=12)} (somme = {a.sum():.6f})")
        print(f"    |erreur|     = {_fmt_vecteur(err, max_aff=12)}  EQM = {float(err @ err):.6f}")

    if config.P <= 6:
        print("\nI(alpha) (Fisher) =")
        print(np.array2string(fisher, precision=4))
    # Deux BCR côte à côte : au vrai alpha (h_r = H @ alpha_reel) et
    # indépendante de alpha, évaluée en alpha = (1/P, ..., 1/P) : c'est la
    # BCR de référence de --stats pour comparer les performances estimateurs.
    h_r0 = data.H @ np.full(config.P, 1.0 / config.P)
    _afficher_bcr(data.H, data.h_r, "BCR avec alpha_reel (h_r = H @ alpha_reel)", crlb=crlb)
    _afficher_bcr(data.H, h_r0, "BCR avec alpha = 1/P (indépendante de alpha_reel)")
    print("\n  -> la BCR 'alpha = 1/P' est la référence de --stats (alpha fixé = 1/P)")

    if args.capteurs:
        cl = classement_capteurs(data.H, data.h_r, critere=args.critere)
        print(f"\nClassement des {config.M} capteurs (critère = {cl.critere}) :")
        print(f"  critère avec tous les capteurs : {cl.valeur_avec:.6f}")
        print("  capteur | critère sans ce capteur")
        for i, v in zip(cl.capteurs, cl.valeurs_sans, strict=True):
            marque = "   <- i* recommandé" if i == cl.i_star else ""
            print(f"  {i:7d} | {v:.6f}{marque}")

    if args.oracle > 0:
        orc = monte_carlo_oracle_capteurs(
            config, methode=args.methode, n_simulations=args.oracle, gamma=args.gamma
        )
        ordre = np.argsort(orc.eqm_sans, kind="stable")
        print(
            f"\nClassement ORACLE des {config.M} capteurs (méthode = {orc.methode}, "
            f"{orc.n_simulations} simulations, EQM empirique sans le capteur) :"
        )
        print("  capteur | EQM sans ce capteur")
        for i in ordre:
            marque = "   <- i* recommandé" if i == orc.i_star else ""
            print(f"  {i:7d} | {orc.eqm_sans[i]:.6f}{marque}")

    if args.retirer > 0:
        H_r, h_r_r, retires = retrait_glouton(data.H, data.h_r, args.retirer, critere=args.critere)
        bcr_r = cramer_rao_bound(H_r, h_r_r)
        var_pred = np.diag(H_r @ bcr_r @ H_r.T)
        print(f"\nRetrait glouton de {args.retirer} capteur(s) (critère = {args.critere}) :")
        print(f"  capteurs retires (ordre du retrait) : {retires}")
        print(f"  capteurs restants : {sorted(set(range(config.M)) - set(retires))}")
        print(f"  trace(BCR) apres retrait = {np.trace(bcr_r):.6f} (avant : {np.trace(crlb):.6f})")
        print(
            f"  variance de prediction de h_r apres retrait : trace(H BCR H^T) = "
            f"{np.trace(H_r @ bcr_r @ H_r.T):.6f}"
        )
        print(f"  diag(H BCR H^T) = {np.array2string(var_pred, precision=4)}")

    # Toutes les figures sont tracées d'abord, puis sorties ENSEMBLE à la fin :
    # fenêtres (un seul plt.show() ouvre toutes les figures en même temps)
    # ou PNG (si --png est donné avec plusieurs figures, suffixe anti-écrasement :
    # out.png -> out-courbe.png, out-comparer.png).
    PNG_DEFAUT = {
        "courbe": "schemas/bcr_vs_capteurs.png",
        "comparer": "schemas/comparaison_methodes.png",
        "stats": "schemas/stats_estimateurs.png",
    }
    figures_actives = [
        n
        for n, on in (
            ("courbe", args.courbe_bcr or args.courbe_glouton),
            ("comparer", args.comparer > 0),
            ("stats", args.stats > 0),
        )
        if on
    ]
    figures: list = []  # (fig, nom)

    def png_pour(nom: str) -> str | None:
        """Chemin PNG pour la figure `nom` (None si affichage fenêtre)."""
        if args.fenetre:
            return None
        if args.png is None:
            return PNG_DEFAUT[nom]
        if len(figures_actives) == 1:
            return args.png
        p = Path(args.png)
        return str(p.with_name(f"{p.stem}-{nom}{p.suffix}"))

    if args.courbe_bcr:
        if args.M > 18:
            raise SystemExit(
                f"--courbe-bcr avec M={args.M} est impossible (coût ~2^M sous-ensembles). "
                "Utilise --courbe-glouton à la place (même courbe, chemin glouton seul)."
            )
        figures.append(
            (
                tracer_courbe_bcr(data.H, data.h_r, critere=args.critere, fenetre=args.fenetre),
                "courbe",
            )
        )

    if args.courbe_glouton:
        if args.var_mc > 0:
            # un seul parcours glouton produit BCR + variance + biais empiriques
            pts_bcr, pts_stats, _alpha_fixe = courbe_bcr_et_variance_glouton(
                data.H, critere=args.critere, n_bruits=args.var_mc
            )
            fig = _tracer_courbe_glouton_points(
                pts_bcr,
                args.critere,
                fenetre=args.fenetre,
                stats_points=pts_stats,
                note=f"\n(+ variance ± se, alpha fixé = 1/P, {args.var_mc} tirages/étape)",
            )
        else:
            fig = tracer_courbe_glouton(
                data.H, data.h_r, critere=args.critere, fenetre=args.fenetre
            )
        figures.append((fig, "courbe"))

    if args.comparer > 0:
        if args.methodes is None:
            methodes = list(METHODES_COMPARAISON)
        elif isinstance(args.methodes, str):  # depuis la CLI : "a,b,c"
            methodes = [m.strip() for m in args.methodes.split(",") if m.strip()]
        else:  # depuis le fichier TOML : liste
            methodes = list(args.methodes)
        comp = comparer_methodes(config, methodes, n_simulations=args.comparer, gamma=args.gamma)
        print(
            f"\nComparaison des estimateurs sur {comp.n_simulations} simulations "
            f"(P={comp.P}, M={comp.M}, gamma={comp.gamma}) :"
        )
        print("  estimateur | ||biais|| | Var totale | EQM=Var+biais² (±std) | EQM/trace(BCR cont)")
        for m, e, s in zip(comp.methodes, comp.eqm_moyen, comp.eqm_std, strict=True):
            var_tot = float(np.sum(comp.variance_err[m]))
            biais2 = float(np.sum(comp.biais[m] ** 2))
            ratio = e / comp.trace_bcr_cont
            print(
                f"  {nom_affichage(m):15s} | {np.sqrt(biais2):.4f}   | {var_tot:.6f}  | "
                f"{e:.6f} ± {s:.4f}    | {ratio:.2f}"
            )
        print(f"  trace(BCR), éq. (14)            = {comp.trace_bcr:.6f}")
        print(f"  trace(BCR contrainte), éq. (16) = {comp.trace_bcr_cont:.6f}")
        figures.append((tracer_barres_comparaison(comp, fenetre=args.fenetre), "comparer"))

    if args.stats > 0:
        stats = monte_carlo_stats(
            config, methodes=("lstsq", "emv_newton"), n_simulations=args.stats
        )
        bcr_diag = np.diag(stats.bcr_moyenne)
        print(
            f"\nStatistiques des estimateurs sur {stats.n_simulations} simulations "
            f"(P={stats.P}, M={stats.M}, alpha_reel fixé = "
            f"{np.array2string(stats.alpha_reel, precision=3)}) :"
        )
        print("  BCR de référence = BCR avec alpha = 1/P (indépendante des alphas réelles)")
        print("  estimateur | composante | E[alpha_hat] | Var(alpha_hat) | E[BCR_pp] (éq. 14)")
        for m in stats.methodes:
            for p in range(stats.P):
                esp, var, borne = stats.esperance[m][p], stats.variance[m][p], bcr_diag[p]
                ligne = f"{nom_affichage(m):18s} | a{p + 1} | {esp:.3f} | {var:.6f} | {borne:.6f}"
                print(f"  {ligne}")
            print(f"  {'':24s} | EQM totale | {stats.eqm[m]:.6f}")
        figures.append((tracer_stats_estimateurs(stats, fenetre=args.fenetre), "stats"))

    if args.mc > 0:
        crlb_moy = monte_carlo_crlb(config, n_simulations=args.mc)
        print(f"CRLB moyenne sur {args.mc} simulations (Monte-Carlo) =")
        print(np.array2string(crlb_moy, precision=4))
        print(f"sd moyens = {np.array2string(np.sqrt(np.diag(crlb_moy)), precision=4)}")

    # Sortie des figures, toutes ensemble à la fin
    if figures:
        if args.fenetre:
            import matplotlib.pyplot as plt

            plt.show()  # ouvre TOUTES les figures en même temps
        else:
            for fig, nom in figures:
                _sauvegarder_figure(fig, png_pour(nom))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
