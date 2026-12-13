"""sdas — simulation de données et estimation de coefficients de mélange.

On reconstruit un scénario observé (« réel ») comme combinaison convexe de
scénarios de référence (alpha >= 0, somme = 1), à partir de mesures bruitées
de capteurs (cf. probleme.md).
"""

from sdas.capteurs import bcr_sans_capteur, classement_capteurs, retrait_glouton
from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.experiments import monte_carlo_classement_capteurs, monte_carlo_crlb
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint, fisher_information
from sdas.simulation import SimulationData, simulate

__version__ = "0.1.0"

__all__ = [
    "SimulationConfig",
    "SimulationData",
    "bcr_sans_capteur",
    "classement_capteurs",
    "cramer_rao_bound",
    "cramer_rao_bound_contraint",
    "estimate",
    "fisher_information",
    "monte_carlo_classement_capteurs",
    "monte_carlo_crlb",
    "retrait_glouton",
    "simulate",
    "__version__",
]
