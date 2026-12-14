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
from sdas.estimation import estimate
from sdas.experiments import (
    METHODES_COMPARAISON,
    ComparaisonMethodes,
    comparer_methodes,
    monte_carlo_crlb,
    monte_carlo_oracle_capteurs,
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
        "--methodes",
        type=str,
        default=argparse.SUPPRESS,
        metavar="LISTE",
        help="méthodes à comparer avec --comparer, séparées par des virgules (défaut: toutes)",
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
    """Trace les courbes (m, valeur) sur une nouvelle figure (échelle log sur y).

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
    ax.set_yscale("log")  # le critère explose près de m = P : échelle log lisible
    ax.set_xlabel("nombre de capteurs restants")
    ax.set_ylabel(f"critère ({critere}), échelle log")
    ax.set_title(titre)
    ax.grid(True, alpha=0.3, which="both")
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
    """Trace la courbe du critère le long du retrait glouton (de M à P).

    À chaque étape, le capteur retiré est le i* du classement sur les
    capteurs restants ; le critère est celui de la BCR recalculée par la
    définition. Coût ~M^2/2 calculs de BCR : utilisable pour tout M.
    Retourne la figure.
    """
    points = courbe_bcr_gloutonne(H, h_r, critere=critere)

    print(f"\nCourbe BCR le long du retrait glouton (critère = {critere}) :")
    print("  capteurs restants | critère")
    for m, v in points:
        print(f"  {m:17d} | {v:.6f}")

    ms = [m for m, _ in points][::-1]  # croissant pour la lisibilité (P -> M)
    vs = [v for _, v in points][::-1]
    return _afficher_courbes(
        [(ms, vs, "retrait glouton", {"color": "tab:orange"})],
        critere,
        fenetre,
        "BCR en fonction du nombre de capteurs\n(retrait glouton)",
    )


def tracer_barres_comparaison(comp: ComparaisonMethodes, fenetre: bool = False):
    """Graphique en barres : EQM empirique par méthode vs bornes de Cramér-Rao.

    Barres = EQM moyenne ||alpha_estime - alpha_reel||^2 sur le Monte-Carlo
    (± écart-type) ; lignes horizontales = trace(BCR) (éq. (14)) et
    trace(BCR contrainte simplexe) (éq. (16)). Échelle log sur y.
    Retourne la figure.
    """
    _choisir_backend(fenetre)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(comp.methodes))
    ax.bar(
        x,
        comp.eqm_moyen,
        yerr=comp.eqm_std,
        capsize=4,
        color="tab:blue",
        alpha=0.8,
        label="EQM empirique (Monte-Carlo)",
    )
    ax.axhline(
        comp.trace_bcr,
        color="tab:red",
        linestyle="--",
        label=f"trace(BCR), éq. (14) = {comp.trace_bcr:.4g}",
    )
    ax.axhline(
        comp.trace_bcr_cont,
        color="tab:green",
        linestyle=":",
        label=f"trace(BCR contrainte), éq. (16) = {comp.trace_bcr_cont:.4g}",
    )
    ax.set_xticks(x, comp.methodes, rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("EQM ||alpha_estime - alpha_reel||², échelle log")
    ax.set_title(
        f"Comparaison des estimateurs — {comp.n_simulations} simulations "
        f"(P={comp.P}, M={comp.M}, gamma={comp.gamma})"
    )
    ax.grid(True, alpha=0.3, which="both", axis="y")
    ax.legend()
    fig.tight_layout()
    return fig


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
    a_estime = estimate(data.H, data.x, method=args.methode, gamma=args.gamma)
    fisher = fisher_information(data.H, data.h_r)
    crlb = cramer_rao_bound(data.H, data.h_r)

    print(
        f"Configuration : P={config.P}, M={config.M}, beta={config.beta}, "
        f"modele={config.modele}, dirichlet_alpha={config.dirichlet_alpha}, h0={args.h0}"
    )
    if args.config:
        print(f"(fichier de config : {args.config})")
    print(f"h_r          = {np.array2string(data.h_r, precision=3)}")
    print(f"x            = {np.array2string(data.x, precision=3)}")
    print(f"alpha_reel   = {np.array2string(a_reel, precision=4)} (somme = {a_reel.sum():.6f})")
    print(
        f"alpha_estime = {np.array2string(a_estime, precision=4)} "
        f"(methode {args.methode}, somme = {a_estime.sum():.6f}, min = {a_estime.min():.2e})"
    )
    print(f"|erreur|     = {np.array2string(np.abs(a_estime - a_reel), precision=4)}")
    print("I(alpha) (Fisher) =")
    print(np.array2string(fisher, precision=4))
    print("CRLB = I(alpha)^-1 =")
    print(np.array2string(crlb, precision=4))
    sd_crlb = np.sqrt(np.diag(crlb))
    print(f"sd theorique (sqrt diag CRLB) = {np.array2string(sd_crlb, precision=4)}")
    crlb_cont = cramer_rao_bound_contraint(data.H, data.h_r)
    print(f"trace(BCR contrainte simplexe, eq. (15)) = {np.trace(crlb_cont):.6f}")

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
    }
    figures_actives = [
        n
        for n, on in (
            ("courbe", args.courbe_bcr or args.courbe_glouton),
            ("comparer", args.comparer > 0),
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
        figures.append(
            (
                tracer_courbe_glouton(data.H, data.h_r, critere=args.critere, fenetre=args.fenetre),
                "courbe",
            )
        )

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
        print("  méthode         | EQM empirique (± écart-type) | EQM / trace(BCR contrainte)")
        for m, e, s in zip(comp.methodes, comp.eqm_moyen, comp.eqm_std, strict=True):
            print(f"  {m:15s} | {e:.6f} ± {s:.6f}          | {e / comp.trace_bcr_cont:.2f}")
        print(f"  trace(BCR), éq. (14)            = {comp.trace_bcr:.6f}")
        print(f"  trace(BCR contrainte), éq. (16) = {comp.trace_bcr_cont:.6f}")
        figures.append((tracer_barres_comparaison(comp, fenetre=args.fenetre), "comparer"))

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
