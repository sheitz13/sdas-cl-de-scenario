"""sdas — simulation de données et estimation de coefficients de mélange.

On reconstruit un scénario observé (« réel ») comme combinaison convexe de
scénarios de référence (alpha >= 0, somme = 1), à partir de mesures bruitées
de capteurs (cf. probleme.md).
"""

from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.experiments import monte_carlo_crlb
from sdas.model import cramer_rao_bound, fisher_information
from sdas.simulation import SimulationData, simulate

__version__ = "0.1.0"

__all__ = [
    "SimulationConfig",
    "SimulationData",
    "cramer_rao_bound",
    "estimate",
    "fisher_information",
    "monte_carlo_crlb",
    "simulate",
    "__version__",
]
