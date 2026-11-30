"""Point d'entrée en ligne de commande.

Exemples :
    uv run sdas --P 4 --M 12 --beta 5 --seed 1
    uv run sdas --P 4 --M 12 --beta 5 --mc 200   # CRLB moyennée sur 200 simulations
"""

from __future__ import annotations

import argparse

import numpy as np

from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.experiments import monte_carlo_crlb
from sdas.model import cramer_rao_bound, fisher_information
from sdas.simulation import simulate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sdas",
        description=(
            "Simule des mesures de capteurs, estime les coefficients de mélange "
            "et calcule la borne de Cramér-Rao (cf. Propre.md)."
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
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire (défaut: 42)")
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = SimulationConfig(
        P=args.P,
        M=args.M,
        beta=args.beta,
        modele=args.modele,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
    )
    data = simulate(config)

    a_reel = data.alpha_reel
    a_estime = estimate(data.H, data.x, method=args.methode)
    fisher = fisher_information(data.H, data.h_r)
    crlb = cramer_rao_bound(data.H, data.h_r)

    print(
        f"Configuration : P={config.P}, M={config.M}, beta={config.beta}, "
        f"modele={config.modele}, dirichlet_alpha={config.dirichlet_alpha}, seed={config.seed}"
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

    if args.mc > 0:
        crlb_moy = monte_carlo_crlb(config, n_simulations=args.mc, seed=args.seed)
        print(f"CRLB moyenne sur {args.mc} simulations (Monte-Carlo) =")
        print(np.array2string(crlb_moy, precision=4))
        print(f"sd moyens = {np.array2string(np.sqrt(np.diag(crlb_moy)), precision=4)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
