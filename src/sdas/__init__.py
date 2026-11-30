"""sdas — simulation de données et estimation de coefficients de mélange.

On reconstruit un scénario observé (« réel ») comme combinaison convexe de
scénarios de référence (alpha >= 0, somme = 1), à partir de mesures bruitées
de capteurs (cf. Propre.md).
"""

from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.model import cramer_rao_bound
from sdas.simulation import SimulationData, simulate

__version__ = "0.1.0"

__all__ = [
    "SimulationConfig",
    "SimulationData",
    "cramer_rao_bound",
    "estimate",
    "simulate",
    "__version__",
]
