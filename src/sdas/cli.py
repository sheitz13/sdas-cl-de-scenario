"""Point d'entrée en ligne de commande.

Exemples :
    uv run sdas --P 4 --M 12 --beta 5
    uv run sdas --P 4 --M 12 --beta 5 --mc 200            # CRLB moyennée sur 200 simulations
    uv run sdas --P 3 --M 10 --capteurs                   # classement des capteurs à retirer
    uv run sdas --P 3 --M 10 --retirer 3 --critere trace  # retrait glouton de 3 capteurs

Aucune graine n'est fixée : chaque exécution produit de nouveaux tirages.
"""

from __future__ import annotations

import argparse

import numpy as np

from sdas.capteurs import CRITERES, classement_capteurs, retrait_glouton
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
    return parser.parse_args(argv)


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

    if args.mc > 0:
        crlb_moy = monte_carlo_crlb(config, n_simulations=args.mc)
        print(f"CRLB moyenne sur {args.mc} simulations (Monte-Carlo) =")
        print(np.array2string(crlb_moy, precision=4))
        print(f"sd moyens = {np.array2string(np.sqrt(np.diag(crlb_moy)), precision=4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
