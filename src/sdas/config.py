"""Configuration de la simulation : tous les paramètres sont fixés en début de programme."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """Paramètres de la simulation (cf. « Paramètres de la simulation » dans probleme.md).

    Attributes:
        P: nombre de scénarios de référence S1, ..., SP.
        M: nombre de capteurs C1, ..., CM (on impose M >= P).
        beta: contrôle la dispersion des scénarios (h[i, j] = U**beta avec U ~ U[0, 1]).
        modele: numéro de la loi de alpha_reel sur le simplexe
            (1 = uniforme sur le simplexe, via une loi de Dirichlet).
        dirichlet_alpha: paramètre de concentration de la Dirichlet de alpha_reel
            (1 = uniforme sur le simplexe ; < 1 = alpha_reel creux ; > 1 = resserré).

    Remarque : aucune graine (`seed`) n'est prévue, à dessein — chaque appel
    produit de nouveaux tirages aléatoires.
    """

    P: int = 3
    M: int = 10
    beta: float = 2.0
    modele: int = 1
    dirichlet_alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.P < 1:
            raise ValueError("P doit être >= 1")
        if self.M < self.P:
            raise ValueError(f"M ({self.M}) doit être >= P ({self.P})")
        if self.beta <= 0:
            raise ValueError("beta doit être strictement positif")
        if self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha doit être strictement positif")
