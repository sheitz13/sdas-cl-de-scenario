"""Configuration de la simulation : tous les paramètres sont fixés en début de programme."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONFIG_DEFAUT = "config.toml"
"""Nom du fichier de config cherché automatiquement à la racine (cwd)."""

_SECTIONS_CONFIG: dict[str, set[str]] = {
    "simulation": {"P", "M", "beta", "modele", "dirichlet_alpha", "h0"},
    "estimation": {"methode", "gamma"},
    "experiences": {
        "mc",
        "capteurs",
        "retirer",
        "critere",
        "courbe_bcr",
        "courbe_glouton",
        "comparer",
        "oracle",
        "stats",
        "var_mc",
        "methodes",
        "courbes",
        "hist",
        "hist_m",
    },
    "affichage": {"png", "fenetre"},
}
"""Sections autorisées dans le fichier TOML et leurs clés."""

CLES_REQUISES: tuple[str, ...] = tuple(
    cle for cles in _SECTIONS_CONFIG.values() for cle in sorted(cles)
)
"""Toutes les clés que le fichier de config doit contenir (pas de défaut dans le code)."""


def charger_config(chemin: str | Path) -> dict:
    """Charge un fichier TOML de configuration et l'aplatit en dict clé -> valeur.

    Les clés sont celles des options CLI (`P`, `methode`, `comparer`, ...),
    réparties en sections `[simulation]`, `[estimation]`, `[experiences]`,
    `[affichage]`. Lève ValueError si une section ou une clé est inconnue.
    """
    chemin = Path(chemin)
    with chemin.open("rb") as f:
        data = tomllib.load(f)
    flat: dict = {}
    for section, valeurs in data.items():
        if section not in _SECTIONS_CONFIG:
            raise ValueError(
                f"section inconnue [{section}] dans {chemin} "
                f"(attendues : {sorted(_SECTIONS_CONFIG)})"
            )
        if not isinstance(valeurs, dict):
            raise ValueError(f"la section [{section}] de {chemin} doit être une table TOML")
        for cle, val in valeurs.items():
            if cle not in _SECTIONS_CONFIG[section]:
                raise ValueError(
                    f"clé inconnue '{cle}' dans [{section}] de {chemin} "
                    f"(attendues : {sorted(_SECTIONS_CONFIG[section])})"
                )
            flat[cle] = val
    return flat


@dataclass(frozen=True)
class SimulationConfig:
    """Paramètres de la simulation (cf. « Paramètres de la simulation » dans probleme.md).

    Attributes:
        P: nombre de scénarios de référence S1, ..., SP.
        M: nombre de capteurs C1, ..., CM (on impose M >= P).
        beta: contrôle la dispersion des scénarios (h[i, j] = h0[i] * U**beta
            avec U ~ U[0, 1], éq. (1) du PDF).
        modele: numéro de la loi de alpha_reel sur le simplexe
            (1 = uniforme sur le simplexe, via une loi de Dirichlet).
        dirichlet_alpha: paramètre de concentration de la Dirichlet de alpha_reel
            (1 = uniforme sur le simplexe ; < 1 = alpha_reel creux ; > 1 = resserré).
        h0: échelle propre à chaque capteur (éq. (1) du PDF) : scalaire appliqué
            à tous les capteurs, ou vecteur de taille M. Défaut 1 partout
            (rétrocompatible). Stocké sous forme de vecteur de taille M.

    Remarque : aucune graine (`seed`) n'est prévue, à dessein — chaque appel
    produit de nouveaux tirages aléatoires.
    """

    P: int = 10
    M: int = 100
    beta: float = 2.0
    modele: int = 1
    dirichlet_alpha: float = 1.0
    h0: float | np.ndarray = 1.0

    def __post_init__(self) -> None:
        if self.P < 1:
            raise ValueError("P doit être >= 1")
        if self.M < self.P:
            raise ValueError(f"M ({self.M}) doit être >= P ({self.P})")
        if self.beta <= 0:
            raise ValueError("beta doit être strictement positif")
        if self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha doit être strictement positif")
        h0 = np.atleast_1d(np.asarray(self.h0, dtype=float))
        if h0.size == 1:
            h0 = np.full(self.M, float(h0.flat[0]))
        if h0.shape != (self.M,):
            raise ValueError(f"h0 doit être un scalaire ou un vecteur de taille M={self.M}")
        if np.any(h0 <= 0):
            raise ValueError("h0 doit être strictement positif")
        object.__setattr__(self, "h0", h0)
