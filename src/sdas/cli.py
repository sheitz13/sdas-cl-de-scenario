"""Point d'entrée en ligne de commande.

Exemples :
    uv run sdas --P 4 --M 12 --beta 5
    uv run sdas --P 4 --M 12 --beta 5 --mc 200            # CRLB moyennée sur 200 simulations
    uv run sdas --P 3 --M 10 --capteurs                   # classement des capteurs à retirer
    uv run sdas --P 3 --M 10 --retirer 3 --critere trace  # retrait glouton de 3 capteurs
    uv run sdas --P 10 --M 100 --courbe-glouton           # courbe BCR gloutonne (M -> P)
    uv run sdas --P 3 --M 10 --courbe-bcr                 # courbe BCR exhaustive (M petit)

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
from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.experiments import monte_carlo_crlb
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint, fisher_information
from sdas.simulation import simulate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sdas",
        description=(
            "Simule des mesures de capteurs, estime les coefficients de mélange "
            "et calcule la borne de Cramér-Rao (cf. probleme.md). "
            "Chaque exécution produit de nouveaux tirages aléatoires."
        ),
    )
    parser.add_argument("--P", type=int, default=3, help="nb de scénarios de référence (défaut: 3)")
    parser.add_argument("--M", type=int, default=10, help="nb de capteurs, M >= P (défaut: 10)")
    parser.add_argument(
        "--beta", type=float, default=2.0, help="dispersion des scénarios V = U**beta (défaut: 2.0)"
    )
    parser.add_argument(
        "--modele",
        type=int,
        default=1,
        choices=[1],
        help="loi de alpha_reel sur le simplexe (défaut: 1 = uniforme, Dirichlet)",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=float,
        default=1.0,
        help="concentration de la Dirichlet de alpha_reel (défaut: 1 = uniforme)",
    )
    parser.add_argument(
        "--methode",
        type=str,
        default="lstsq_simplexe",
        help="méthode d'estimation de alpha (défaut: lstsq_simplexe)",
    )
    parser.add_argument(
        "--mc",
        type=int,
        default=0,
        metavar="N",
        help="moyenne la CRLB sur N simulations Monte-Carlo (défaut: 0 = désactivé)",
    )
    parser.add_argument(
        "--h0",
        type=float,
        default=1.0,
        help="échelle h0 des capteurs (éq. (1) du PDF), appliquée à tous (défaut: 1)",
    )
    parser.add_argument(
        "--capteurs",
        action="store_true",
        help="affiche le classement complet des capteurs (du plus sûr à retirer au plus "
        "critique) et le capteur recommandé i*",
    )
    parser.add_argument(
        "--retirer",
        type=int,
        default=0,
        metavar="K",
        help="retrait glouton de K capteurs (classement recalculé à chaque étape), puis "
        "affiche la BCR et la variance de prédiction de h_r après retrait",
    )
    parser.add_argument(
        "--critere",
        type=str,
        default="h_r",
        choices=list(CRITERES),
        help="critère de classement : 'h_r' = variance de prédiction de la hauteur d'eau "
        "(défaut), 'trace' = EQM sur alpha = trace(BCR)",
    )
    parser.add_argument(
        "--courbe-bcr",
        action="store_true",
        help="explore toutes les possibilités de retrait (tous les sous-ensembles de "
        "capteurs, de M à P) et affiche la courbe du meilleur critère atteignable en "
        "fonction du nombre de capteurs restants, avec le chemin glouton en pointillé "
        "(coût exponentiel ~2^M : refusé si M > 18, utiliser --courbe-glouton)",
    )
    parser.add_argument(
        "--courbe-glouton",
        action="store_true",
        help="trace la courbe du critère en fonction du nombre de capteurs restants "
        "le long du retrait glouton (de M à P) : ~M^2/2 calculs de BCR, utilisable "
        "pour tout M (ex. M=100, P=10)",
    )
    parser.add_argument(
        "--png",
        type=str,
        default=None,
        metavar="CHEMIN",
        help="avec --courbe-bcr/--courbe-glouton : sauvegarde la courbe dans ce "
        "fichier PNG (défaut si --fenetre n'est pas passé : schemas/bcr_vs_capteurs.png)",
    )
    parser.add_argument(
        "--fenetre",
        action="store_true",
        help="avec --courbe-bcr/--courbe-glouton : ouvre la courbe dans une fenêtre "
        "matplotlib interactive (machine avec écran ; sans écran, utiliser --png)",
    )
    return parser.parse_args(argv)


def _afficher_courbes(
    courbes: list[tuple[list[int], list[float], str, dict]],
    critere: str,
    png: str | None,
    fenetre: bool,
    titre: str,
) -> None:
    """Trace les courbes (m, valeur) et produit la figure (échelle log sur y).

    `courbes` : liste de (ms, vs, label, kwargs pour ax.plot), ms croissant.
    Sortie : fenêtre matplotlib si `fenetre=True`, sinon sauvegarde PNG
    (chemin `png`, ou `schemas/bcr_vs_capteurs.png` par défaut).
    """
    import matplotlib

    if not fenetre:
        matplotlib.use("Agg")  # backend sans écran, toujours fiable
        if png is None:
            png = "schemas/bcr_vs_capteurs.png"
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

    if png is not None:
        chemin = Path(png)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin, dpi=150)
        plt.close(fig)
        print(f"Courbe sauvegardée dans : {chemin.resolve()}")
    else:
        plt.show()


def tracer_courbe_bcr(
    H: np.ndarray, h_r: np.ndarray, critere: str, png: str | None = None, fenetre: bool = False
) -> None:
    """Explore toutes les possibilités de retrait et trace la courbe du critère.

    Pour chaque nombre de capteurs restants m (de M à P), calcule le critère
    minimal atteignable sur tous les sous-ensembles de m capteurs (courbe
    pleine), ainsi que le critère le long du retrait glouton (pointillé),
    imprime le tableau puis produit la figure.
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
    _afficher_courbes(
        [
            (ms, vs, "min sur toutes les possibilités", {"color": "tab:blue"}),
            (mg, vg, "retrait glouton", {"color": "tab:orange", "linestyle": "--", "marker": "s"}),
        ],
        critere,
        png,
        fenetre,
        "BCR en fonction du nombre de capteurs\n(min exhaustif vs retrait glouton)",
    )


def tracer_courbe_glouton(
    H: np.ndarray, h_r: np.ndarray, critere: str, png: str | None = None, fenetre: bool = False
) -> None:
    """Trace la courbe du critère le long du retrait glouton (de M à P).

    À chaque étape, le capteur retiré est le i* du classement sur les
    capteurs restants ; le critère est celui de la BCR recalculée par la
    définition. Coût ~M^2/2 calculs de BCR : utilisable pour tout M.
    """
    points = courbe_bcr_gloutonne(H, h_r, critere=critere)

    print(f"\nCourbe BCR le long du retrait glouton (critère = {critere}) :")
    print("  capteurs restants | critère")
    for m, v in points:
        print(f"  {m:17d} | {v:.6f}")

    ms = [m for m, _ in points][::-1]  # croissant pour la lisibilité (P -> M)
    vs = [v for _, v in points][::-1]
    _afficher_courbes(
        [(ms, vs, "retrait glouton", {"color": "tab:orange"})],
        critere,
        png,
        fenetre,
        "BCR en fonction du nombre de capteurs\n(retrait glouton)",
    )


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
    a_estime = estimate(data.H, data.x, method=args.methode)
    fisher = fisher_information(data.H, data.h_r)
    crlb = cramer_rao_bound(data.H, data.h_r)

    print(
        f"Configuration : P={config.P}, M={config.M}, beta={config.beta}, "
        f"modele={config.modele}, dirichlet_alpha={config.dirichlet_alpha}, h0={args.h0}"
    )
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

    if args.courbe_bcr:
        if args.M > 18:
            raise SystemExit(
                f"--courbe-bcr avec M={args.M} est impossible (coût ~2^M sous-ensembles). "
                "Utilise --courbe-glouton à la place (même courbe, chemin glouton seul)."
            )
        tracer_courbe_bcr(
            data.H, data.h_r, critere=args.critere, png=args.png, fenetre=args.fenetre
        )

    if args.courbe_glouton:
        tracer_courbe_glouton(
            data.H, data.h_r, critere=args.critere, png=args.png, fenetre=args.fenetre
        )

    if args.mc > 0:
        crlb_moy = monte_carlo_crlb(config, n_simulations=args.mc)
        print(f"CRLB moyenne sur {args.mc} simulations (Monte-Carlo) =")
        print(np.array2string(crlb_moy, precision=4))
        print(f"sd moyens = {np.array2string(np.sqrt(np.diag(crlb_moy)), precision=4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
