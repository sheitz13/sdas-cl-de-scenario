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
    HistogrammeBCR,
    StatsMonteCarlo,
    comparer_methodes,
    courbe_bcr_et_variance_glouton,
    histogramme_bcr_alpha,
    monte_carlo_crlb,
    monte_carlo_oracle_capteurs,
    monte_carlo_stats,
)
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint, fisher_information
from sdas.simulation import simulate

COURBES_GLOUTON = ("bcr_1p", "bcr_reel", "var", "biais")
"""Courbes affichables sur les graphes --courbe-glouton (option --courbes) :

- 'bcr_1p'   : trace(BCR) avec alpha = 1/P (h_r0 = H @ (1/P)) — BCR indépendante
               de alpha_reel -> graphe 'courbe' ;
- 'bcr_reel' : idem avec alpha_reel, sur le MÊME chemin -> graphe 'courbe' ;
- 'var'      : trace(Cov) empirique des estimateurs (à alpha_reel) vs
               trace(BCR) alpha = 1/P, un seul axe -> graphe 'var' (var_mc > 0) ;
- 'biais'    : biais de l'estimateur (à alpha_reel) vs nombre de capteurs,
               ± 1σ (se_biais) -> graphe 'biais' (var_mc > 0).
"""

# Légendes/couleurs UNIFIÉES des courbes BCR, identiques sur tous les graphes
# (graphe 'courbe' et graphe 'var') pour pouvoir les comparer visuellement.
LABEL_BCR_1P = "BCR, alpha = 1/P"
COULEUR_BCR_1P = "tab:orange"
LABEL_BCR_REEL = "BCR, alpha_reel"
COULEUR_BCR_REEL = "tab:blue"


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
        "--courbes",
        type=str,
        default=argparse.SUPPRESS,
        metavar="LISTE",
        help="courbes affichees sur les graphes --courbe-glouton, separees par des virgules "
        f"(defaut: {','.join(COURBES_GLOUTON)}) : 'bcr_1p' = trace(BCR) alpha = 1/P "
        "(independante de alpha), 'bcr_reel' = trace(BCR) alpha_reel (meme chemin glouton, "
        "pour comparer les deux), 'var' = trace(Cov) des estimateurs vs trace(BCR) alpha=1/P "
        "(un seul axe), 'biais' = biais de l'EMV Newton vs nb de capteurs, ± 1 sigma "
        "('var' et 'biais' necessitent var_mc > 0)",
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
        "--hist",
        type=int,
        nargs="?",
        const=1000,
        default=argparse.SUPPRESS,
        metavar="N",
        help="histogramme de trace(BCR) à --hist-m capteurs fixés (sous-ensemble du chemin "
        "glouton), sur N tirages de alpha ~ Dirichlet(dirichlet_alpha), comparé à la "
        "référence alpha = 1/P (défaut si flag seul : 1000 tirages ; 0 = off)",
    )
    parser.add_argument(
        "--hist-m",
        type=int,
        default=argparse.SUPPRESS,
        metavar="M",
        help="nombre de capteurs conservés pour --hist (défaut dans config.toml : 20, P <= m <= M)",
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
    ylabel: str | None = None,
):
    """Trace les courbes (m, valeur) sur une nouvelle figure (échelle linéaire sur y).

    `courbes` : liste de (ms, vs, label, kwargs pour ax.plot), ms croissant.
    `ylabel` : étiquette de l'axe y (défaut : f"critère ({critere})").
    Retourne la figure (matplotlib) : c'est l'appelant qui décide de la
    sauvegarder (PNG) ou de l'afficher (fenêtre, toutes les figures d'un coup).
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for ms, vs, label, kwargs in courbes:
        kwargs = {"marker": "o", **kwargs}  # marker par défaut, surchargeable
        ax.plot(ms, vs, label=label, **kwargs)
    if courbes:  # sinon pas de courbe à annoter (graphe 'var' seul)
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
    ax.set_ylabel(ylabel if ylabel is not None else f"critère ({critere})")
    ax.set_title(titre)
    ax.grid(True, alpha=0.3, which="major")
    if courbes:  # pas de légende si aucune courbe BCR (ex. --courbes var seul)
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


def _imprimer_tableau_glouton(
    points: list[tuple[int, float]],
    critere: str,
    bcr_reel_points: list[tuple[int, float]] | None = None,
) -> None:
    """Imprime le tableau des trace(BCR) le long du retrait glouton (de M à P).

    Si `bcr_reel_points` est fourni, les deux trace(BCR) sont côte à côte
    (mêmes m : même chemin glouton) pour comparer alpha = 1/P et alpha_reel.
    """
    print(f"\nCourbe BCR le long du retrait glouton (critère de retrait = {critere}) :")
    if bcr_reel_points is not None:
        reel_par_m = dict(bcr_reel_points)
        print("  capteurs restants | trace(BCR) alpha = 1/P | trace(BCR) alpha_reel")
        for m, v in points:
            print(f"  {m:17d} | {v:.6f} | {reel_par_m[m]:.6f}")
    else:
        print("  capteurs restants | trace(BCR) alpha = 1/P")
        for m, v in points:
            print(f"  {m:17d} | {v:.6f}")


def _tracer_courbes_bcr_glouton(
    points: list[tuple[int, float]],
    critere: str,
    fenetre: bool = False,
    note: str = "",
    bcr_reel_points: list[tuple[int, float]] | None = None,
    courbes: tuple[str, ...] = COURBES_GLOUTON,
):
    """Figure dédiée aux SEULES courbes trace(BCR) le long du retrait glouton (de M à P).

    On affiche **trace(BCR)** (éq. (14) : sum_p Var(alpha_hat_p) >= trace(BCR)),
    la grandeur directement comparable à la variance des estimateurs du graphe
    var — un seul axe, mêmes échelles que ce graphe. `critere` ne sert ici qu'au
    titre (critère de RETRAIT des capteurs), pas à l'affichage.

    - `points` : (m, trace(BCR)) avec alpha = 1/P (h_r0 = H @ (1/P)) — BCR de
      référence, indépendante de alpha_reel ;
    - `bcr_reel_points` : (m, trace(BCR)) avec alpha_reel sur le MÊME chemin
      glouton, pour comparer les deux BCR courbe à courbe ;
    - `courbes` : quelles BCR afficher ('bcr_1p' et/ou 'bcr_reel').

    Les variances empiriques ne sont PAS sur ce graphe : elles ont leur propre
    figure (`_tracer_var_glouton`), pour ne pas surcharger.
    """
    ms = [m for m, _ in points][::-1]  # croissant pour la lisibilité (P -> M)
    vs = [v for _, v in points][::-1]
    courbes_bcr: list[tuple[list[int], list[float], str, dict]] = []
    if "bcr_1p" in courbes:
        courbes_bcr.append((ms, vs, f"{LABEL_BCR_1P} — trace(BCR)", {"color": COULEUR_BCR_1P}))
    if "bcr_reel" in courbes and bcr_reel_points is not None:
        msr = [m for m, _ in bcr_reel_points][::-1]
        vsr = [v for _, v in bcr_reel_points][::-1]
        courbes_bcr.append(
            (
                msr,
                vsr,
                f"{LABEL_BCR_REEL} — trace(BCR)",
                {"color": COULEUR_BCR_REEL, "linestyle": "--", "marker": "s"},
            )
        )
    return _afficher_courbes(
        courbes_bcr,
        critere,
        fenetre,
        f"trace(BCR) en fonction du nombre de capteurs\n(retrait selon '{critere}'){note}",
        ylabel="trace(BCR)",
    )


def _tracer_var_glouton(
    stats_points: list[tuple[int, dict[str, dict[str, float]]]],
    fenetre: bool = False,
    note: str = "",
    bcr_trace_points: list[tuple[int, float]] | None = None,
    bcr_reel_trace_points: list[tuple[int, float]] | None = None,
):
    """Figure dédiée à la variance empirique ± σ/√N des estimateurs (de M à P),
    comparée à trace(BCR) — UN SEUL axe, car mêmes unités (éq. (14)).

    - `stats_points` : (m, {méthode: {"var", "se_var", "biais", "se_biais"}}),
      variance mesurée à alpha_reel (bruit x ~ Exp((H @ alpha_reel)[S])),
      H/S/alpha_reel fixés par étape -> une courbe par estimateur (pointillés,
      ± σ/√N) : var = E ||alpha_hat - E[alpha_hat]||^2 = trace de la matrice de
      covariance de l'estimateur (somme des Var(alpha_hat_p)) ;
    - `bcr_trace_points` : (m, **trace(BCR)** avec alpha = 1/P) sur le MÊME
      chemin, même couleur que sur le graphe BCR (COULEUR_BCR_1P) : étalon
      indépendant des alphas ;
    - `bcr_reel_trace_points` : (m, trace(BCR) avec **alpha_reel**) en pointillé
      (COULEUR_BCR_REEL) : la **borne stricte** au point où la variance est
      mesurée — c'est celle à lire pour l'éq. (14) (trace(Cov) >= trace(BCR)
      ne vaut que sans biais, au même alpha). Si trace(Cov) passe sous
      trace(BCR alpha_reel), c'est la signature d'un biais (la CRLB ne borne que
      les estimateurs sans biais). Indépendamment de `--critere` : on trace
      toujours trace(BCR).

    Lecture : trace(Cov) >= trace(BCR) (éq. (14)) ; l'EMV Newton doit « toucher »
    la courbe BCR (estimateur efficace), le MCO reste au-dessus (perte d'efficacité).
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ms = [p[0] for p in stats_points][::-1]  # croissant (P -> M)
    couleurs = ["tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive"]
    for j, m in enumerate(stats_points[0][1]):
        vv = [p[1][m]["var"] for p in stats_points][::-1]
        ee = [p[1][m]["se_var"] for p in stats_points][::-1]
        ax.errorbar(
            ms,
            vv,
            yerr=ee,
            marker="^",
            linestyle=":",
            capsize=3,
            color=couleurs[j % len(couleurs)],
            label=f"trace(Cov) ± σ/√N — {nom_affichage(m)}",
        )
    if bcr_trace_points is not None:  # trace(BCR) alpha = 1/P, même axe (éq. (14))
        mb = [m for m, _ in bcr_trace_points][::-1]
        vb = [v for _, v in bcr_trace_points][::-1]
        ax.plot(mb, vb, marker="o", color=COULEUR_BCR_1P, label=f"{LABEL_BCR_1P} — trace(BCR)")
    if bcr_reel_trace_points is not None:  # trace(BCR) alpha_reel : borne stricte (pointillé)
        mbr = [m for m, _ in bcr_reel_trace_points][::-1]
        vbr = [v for _, v in bcr_reel_trace_points][::-1]
        ax.plot(
            mbr,
            vbr,
            marker="s",
            linestyle="--",
            color=COULEUR_BCR_REEL,
            label=f"{LABEL_BCR_REEL} — trace(BCR)",
        )
    ax.set_xlabel("nombre de capteurs restants")
    ax.set_ylabel("trace(Cov) estimateur  /  trace(BCR)")
    ax.set_title(
        f"trace(Cov) des estimateurs (à alpha_reel) vs trace(BCR), éq. (14)\n"
        f"BCR évaluée en alpha = 1/P{note}"
    )
    ax.grid(True, alpha=0.3, which="major")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _tracer_biais_glouton(
    stats_points: list[tuple[int, dict[str, dict[str, float]]]],
    fenetre: bool = False,
    note: str = "",
    methode: str = "lstsq",
    n_bruits: int = 1,
):
    """Figure dédiée au BIAIS de `methode` (à alpha_reel) en fonction du nombre de
    capteurs restants (de M à P), avec l'incertitude à ± 1σ ET le plancher Monte-Carlo.

    Défaut : `methode = "lstsq"` (MCO) — l'EMV Newton étant biaisé (projection
    sur le simplexe), il n'est plus étudié par défaut.

    `stats_points` : (m, {méthode: {"var", "se_var", "biais", "se_biais"}}) ;
    on trace `biais = ||E[alpha_hat] − alpha_reel||` (norme du vecteur de biais)
    avec `yerr = se_biais = σ/√K` (K = n_bruits tirages par étape).

    ⚠️ Le ± 1σ (se_biais) N'EST PAS le seuil de détection du biais : la norme d'une
    moyenne bruitée est toujours positive, donc même un estimateur exactement
    sans biais afficherait en moyenne un « biais » = plancher MC :
        plancher = sqrt(trace(Cov) / K)      (trace(Cov) = var empirique)
    Ce plancher est tracé en pointillé : un point DANS cette zone = biais non
    détectable statistiquement. Un vrai biais = point nettement AU-DESSUS.
    Un seul axe.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ms = [p[0] for p in stats_points][::-1]  # croissant (P -> M)
    bb = [p[1][methode]["biais"] for p in stats_points][::-1]
    ss = [p[1][methode]["se_biais"] for p in stats_points][::-1]
    vv = [p[1][methode]["var"] for p in stats_points][::-1]
    ax.errorbar(
        ms,
        bb,
        yerr=ss,
        marker="o",
        capsize=3,
        color="tab:red",
        label=f"{nom_affichage(methode)} : ||biais|| ± 1σ",
    )
    # plancher Monte-Carlo : sqrt(trace(Cov)/K) — en dessous, le biais est non détectable
    plancher = np.sqrt(np.asarray(vv) / max(n_bruits, 1))
    ax.plot(
        ms,
        plancher,
        linestyle="--",
        color="black",
        label=f"plancher MC √(trace(Cov)/K), K={n_bruits} — en dessous = biais non détectable",
    )
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("nombre de capteurs restants")
    ax.set_ylabel("||biais|| = ||E[alpha_hat] − alpha_reel||")
    ax.set_title(
        f"Biais de l'estimateur {nom_affichage(methode)} (à alpha_reel) ± 1σ\n"
        f"vs nombre de capteurs{note}"
    )
    ax.grid(True, alpha=0.3, which="major")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def tracer_histogramme_bcr(hist: HistogrammeBCR, fenetre: bool = False):
    """Histogramme des trace(BCR) à m capteurs fixés (sous-ensemble du chemin
    glouton), sur `n_tirages` alphas ~ Dirichlet, avec la référence alpha = 1/P
    en ligne verticale : alpha = 1/P est-il représentatif de la BCR obtenue
    pour un alpha quelconque ? Retourne la figure.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        hist.valeurs,
        bins=40,
        color="tab:blue",
        alpha=0.75,
        label=(
            f"trace(BCR) sur {hist.n_tirages} tirages de alpha "
            f"~ Dirichlet({hist.dirichlet_alpha:g})"
        ),
    )
    ax.axvline(
        hist.bcr_1p,
        color=COULEUR_BCR_1P,
        linewidth=2,
        label=f"{LABEL_BCR_1P} — trace(BCR) = {hist.bcr_1p:.4g} (optimisation du retrait)",
    )
    ax.set_xlabel(f"trace(BCR) à m = {hist.m} capteurs (sous-ensemble fixé)")
    ax.set_ylabel("nb de tirages de alpha")
    ax.set_title(
        f"trace(BCR) à m = {hist.m} capteurs pour des alphas quelconques\n"
        f"vs la référence alpha = 1/P (BCR et retrait optimisés sur 1/P)"
    )
    ax.grid(True, alpha=0.3, which="major", axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def tracer_barres_comparaison(comp: ComparaisonMethodes, fenetre: bool = False):
    """Deux panneaux par estimateur : norme du vecteur de biais, puis variance vs BCR.

    Le biais est un VECTEUR de taille P (biais_p = E[alpha_hat_p] - alpha_reel_p) ;
    le panneau 1 en montre la norme ||biais|| = sqrt(sum_p biais_p^2) — le terme
    de biais de l'EQM (EQM = Var + ||biais||^2) ; 0 = estimateur sans biais -> BCR
    pertinente (éq. (13)-(14)). Panneau 2 : variance totale de l'erreur
    (= trace(Cov)), comparée aux lignes trace(BCR) (éq. (14)) et trace(BCR
    contrainte) (éq. (16)).

    Barres d'erreur = erreur standard Monte-Carlo σ/√N (plus de tirages N ->
    barres / sqrt(N)) ; le biais estimé converge vers le vrai biais de l'estimateur.
    Échelle linéaire. Retourne la figure.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    x = np.arange(len(comp.methodes))
    noms = [nom_affichage(m) for m in comp.methodes]
    var_tot = np.array([float(np.sum(comp.variance_err[m])) for m in comp.methodes])
    biais_norm = np.array([float(np.linalg.norm(comp.biais[m])) for m in comp.methodes])
    # erreur standard Monte-Carlo = σ/√N : se(biais) = sqrt(Var(err)/N), se(Var) = std(EQM)/√N
    se_biais = np.sqrt(var_tot / comp.n_simulations)
    se_var = comp.eqm_std / np.sqrt(comp.n_simulations)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # panneau 1 : NORME du vecteur de biais (résumé scalaire, P composantes)
    ax1.bar(
        x,
        biais_norm,
        yerr=se_biais,
        capsize=4,
        color="tab:orange",
        alpha=0.85,
        label="||biais|| ± σ/√N",
    )
    ax1.axhline(0.0, color="black", linewidth=1)
    ax1.set_xticks(x, noms, rotation=20, ha="right")
    ax1.set_ylabel("||biais||")
    ax1.set_title(f"Norme du vecteur de biais\n(||biais||, {comp.P} composantes, 0 = sans biais)")
    ax1.grid(True, alpha=0.3, which="major", axis="y")
    ax1.legend(fontsize=8)

    # panneau 2 : variance vs BCR
    ax2.bar(
        x,
        var_tot,
        yerr=se_var,
        capsize=4,
        color="tab:blue",
        alpha=0.85,
        label="Var ± σ/√N (= trace(Cov))",
    )
    ax2.axhline(
        comp.trace_bcr,
        color="tab:red",
        linestyle="--",
        label=f"trace(BCR) = {comp.trace_bcr:.4g}",
    )
    ax2.axhline(
        comp.trace_bcr_cont,
        color="tab:green",
        linestyle=":",
        label=f"trace(BCR contrainte) = {comp.trace_bcr_cont:.4g}",
    )
    ax2.set_xticks(x, noms, rotation=20, ha="right")
    ax2.set_ylabel("variance totale de l'erreur")
    ax2.set_title("Variance vs BCR")
    ax2.grid(True, alpha=0.3, which="major", axis="y")
    ax2.legend(fontsize=8)

    fig.suptitle(f"Estimateurs vs BCR — {comp.n_simulations} sims (P={comp.P}, M={comp.M})")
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
    # --courbes : str "a,b" depuis la CLI, liste depuis le fichier TOML
    if isinstance(args.courbes, str):
        courbes = tuple(c.strip() for c in args.courbes.split(",") if c.strip())
    else:
        courbes = tuple(args.courbes)
    if not courbes or any(c not in COURBES_GLOUTON for c in courbes):
        raise SystemExit(
            f"--courbes invalide : {args.courbes!r} (attendu : sous-ensemble de {COURBES_GLOUTON})"
        )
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
    print(
        "  (EMV Newton : biaisé par la projection sur le simplexe à taille finie ->"
        " non étudié dans la suite ; on se concentre sur le MCO)"
    )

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
        "var": "schemas/var_vs_capteurs.png",
        "biais": "schemas/biais_vs_capteurs.png",
        "hist": "schemas/histo_bcr_alpha.png",
        "comparer": "schemas/comparaison_methodes.png",
        "stats": "schemas/stats_estimateurs.png",
    }
    figures_actives = [
        n
        for n, on in (
            (
                "courbe",
                args.courbe_bcr
                or (args.courbe_glouton and any(c in courbes for c in ("bcr_1p", "bcr_reel"))),
            ),
            ("var", args.courbe_glouton and "var" in courbes and args.var_mc > 0),
            ("biais", args.courbe_glouton and "biais" in courbes and args.var_mc > 0),
            ("hist", args.hist > 0),
            ("comparer", args.comparer > 0),
            ("stats", args.stats > 0),
        )
        if on
    ]
    figures: list = []  # (fig, nom)

    # méthodes à comparer (str "a,b" depuis la CLI, liste depuis le fichier TOML) ;
    # défaut config : ["lstsq"] (MCO seul — l'EMV Newton est biaisé, non étudié)
    if isinstance(args.methodes, str):
        methodes = [m.strip() for m in args.methodes.split(",") if m.strip()]
    else:
        methodes = list(args.methodes)
    if not methodes:
        methodes = list(METHODES_COMPARAISON)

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
        # un seul parcours glouton (piloté par alpha = 1/P et le critère de retrait)
        # produit les deux courbes trace(BCR) + la variance empirique à alpha_reel
        pts_bcr, pts_bcr_reel, pts_stats = courbe_bcr_et_variance_glouton(
            data.H, critere=args.critere, n_bruits=args.var_mc, alpha_reel=data.alpha_reel
        )
        # graphe 1 : SEULEMENT les courbes BCR choisies (bcr_1p et/ou bcr_reel)
        if any(c in courbes for c in ("bcr_1p", "bcr_reel")):
            _imprimer_tableau_glouton(
                pts_bcr,
                args.critere,
                bcr_reel_points=pts_bcr_reel if "bcr_reel" in courbes else None,
            )
            figures.append(
                (
                    _tracer_courbes_bcr_glouton(
                        pts_bcr,
                        args.critere,
                        fenetre=args.fenetre,
                        bcr_reel_points=pts_bcr_reel,
                        courbes=courbes,
                    ),
                    "courbe",
                )
            )
        # graphe 2, séparé : la variance empirique seule (si var_mc > 0)
        if "var" in courbes:
            if pts_stats is None:
                print("  (var_mc = 0 : pas de variance empirique -> graphe 'var' non produit)")
            else:
                figures.append(
                    (
                        _tracer_var_glouton(
                            pts_stats,
                            fenetre=args.fenetre,
                            note=f", variance mesurée à alpha_reel, "
                            f"{args.var_mc} tirages de bruit/étape",
                            bcr_trace_points=pts_bcr,  # trace(BCR) alpha = 1/P, même axe
                            bcr_reel_trace_points=pts_bcr_reel,  # borne stricte, pointillé
                        ),
                        "var",
                    )
                )
        # graphe 3, séparé : le biais de l'estimateur étudié (MCO par défaut) ± 1σ
        if "biais" in courbes:
            if pts_stats is None:
                print("  (var_mc = 0 : pas de stats -> graphe 'biais' non produit)")
            else:
                figures.append(
                    (
                        _tracer_biais_glouton(
                            pts_stats,
                            fenetre=args.fenetre,
                            note=f", biais à alpha_reel, {args.var_mc} tirages de bruit/étape",
                            methode=methodes[0],  # estimateur étudié (défaut config : MCO)
                            n_bruits=args.var_mc,
                        ),
                        "biais",
                    )
                )

    # histogramme de trace(BCR) à m capteurs fixés, sur des tirages de alpha :
    # alpha = 1/P (sur lequel BCR et retrait sont optimisés) est-il représentatif ?
    if args.hist > 0:
        if not config.P <= args.hist_m <= config.M:
            raise SystemExit(
                f"--hist-m={args.hist_m} invalide : il faut P <= m <= M "
                f"(P={config.P}, M={config.M})"
            )
        hist = histogramme_bcr_alpha(
            data.H,
            critere=args.critere,
            m=args.hist_m,
            dirichlet_alpha=args.dirichlet_alpha,
            n_tirages=args.hist,
        )
        vals = hist.valeurs
        au_dessus = float(np.mean(vals > hist.bcr_1p))
        print(f"\nHistogramme trace(BCR) à m={hist.m} capteurs (sous-ensemble du chemin glouton) :")
        print(f"  sous-ensemble retenu : {hist.sous_ensemble}")
        print(
            f"  {hist.n_tirages} tirages de alpha ~ Dirichlet({args.dirichlet_alpha:g})"
            " — même H, même sous-ensemble, seul alpha varie"
        )
        print(f"  référence alpha = 1/P : trace(BCR) = {hist.bcr_1p:.6f}")
        print(
            f"  tirages : moyenne = {vals.mean():.6f} | médiane = {np.median(vals):.6f} | "
            f"min = {vals.min():.6f} | max = {vals.max():.6f}"
        )
        print(
            f"  quantiles 10% / 90% : {np.quantile(vals, 0.1):.6f} / {np.quantile(vals, 0.9):.6f}"
        )
        print(
            f"  fraction de tirages > référence : {au_dessus:.1%}   "
            f"(<= référence : {1 - au_dessus:.1%})"
        )
        figures.append((tracer_histogramme_bcr(hist, fenetre=args.fenetre), "hist"))

    if args.comparer > 0:
        comp = comparer_methodes(config, methodes, n_simulations=args.comparer, gamma=args.gamma)
        print(
            f"\nComparaison des estimateurs sur {comp.n_simulations} simulations "
            f"(P={comp.P}, M={comp.M}, gamma={comp.gamma}) :"
        )
        print(
            "  estimateur | ||biais|| | Var totale | EQM=Var+biais² (±σ/√N) | EQM/trace(BCR cont)"
        )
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
        stats = monte_carlo_stats(config, methodes=tuple(methodes), n_simulations=args.stats)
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
