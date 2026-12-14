"""Expériences possibles dès maintenant, sans même choisir d'estimateur.

La borne de Cramér-Rao ne dépend que du modèle (H, h_r), pas de l'estimateur :
on peut donc déjà l'étudier, par exemple en la moyennant sur plusieurs tirages
(Monte-Carlo) pour voir son comportement en fonction de `beta`, `P`, `M`...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdas.capteurs import CRITERES, classement_capteurs
from sdas.config import SimulationConfig
from sdas.estimation import estimate, methodes_disponibles
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint
from sdas.simulation import simulate

METHODES_COMPARAISON = ("lstsq", "lstsq_simplexe", "emv_newton", "mcnl", "map")


def monte_carlo_crlb(config: SimulationConfig, n_simulations: int) -> np.ndarray:
    """Moyenne de la CRLB sur `n_simulations` tirages aléatoires (H, alpha_reel, h_r, x).

    Aucune graine n'est fixée : chaque appel produit de nouveaux tirages.
    Retourne la matrice moyenne E[CRLB], de taille P x P.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    rng = np.random.default_rng()
    total = np.zeros((config.P, config.P))
    for _ in range(n_simulations):
        data = simulate(config, rng=rng)
        total += cramer_rao_bound(data.H, data.h_r)
    return total / n_simulations


@dataclass(frozen=True)
class MonteCarloClassement:
    """Moyenne du classement des capteurs sur plusieurs tirages Monte-Carlo.

    Attributes:
        critere: critère utilisé ("trace" ou "h_r").
        n_simulations: nombre de tirages moyennés.
        valeurs_moyennes: valeur moyenne du critère sans chaque capteur
            (indicée par capteur, 0..M-1) — le plus petit = à retirer.
        frequences_i_star: fréquence d'apparition de chaque capteur comme
            capteur recommandé i* sur les tirages.
        i_star: capteur recommandé en moyenne = argmin de `valeurs_moyennes`.
    """

    critere: str
    n_simulations: int
    valeurs_moyennes: np.ndarray
    frequences_i_star: np.ndarray
    i_star: int


def monte_carlo_classement_capteurs(
    config: SimulationConfig,
    n_simulations: int,
    critere: str = "h_r",
    seed: int | None = None,
) -> MonteCarloClassement:
    """Moyenne du classement des capteurs sur `n_simulations` tirages.

    H et h_r (donc la BCR) étant aléatoires, on moyenne le critère sans
    chaque capteur et on compte à quelle fréquence chaque capteur est le
    recommandé i*.

    `seed` est **optionnel** : None = comportement actuel (tirages nouveaux à
    chaque appel) ; une valeur fixée donne un résultat reproductible.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    if critere not in CRITERES:
        raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")
    rng = np.random.default_rng(seed)
    M = config.M
    somme_valeurs = np.zeros(M)
    compte_etoile = np.zeros(M)
    for _ in range(n_simulations):
        data = simulate(config, rng=rng)
        cl = classement_capteurs(data.H, data.h_r, critere=critere)
        valeurs_par_capteur = np.empty(M)
        valeurs_par_capteur[cl.capteurs] = cl.valeurs_sans
        somme_valeurs += valeurs_par_capteur
        compte_etoile[cl.i_star] += 1.0
    valeurs_moy = somme_valeurs / n_simulations
    return MonteCarloClassement(
        critere=critere,
        n_simulations=n_simulations,
        valeurs_moyennes=valeurs_moy,
        frequences_i_star=compte_etoile / n_simulations,
        i_star=int(np.argmin(valeurs_moy)),
    )


@dataclass(frozen=True)
class ComparaisonMethodes:
    """Comparaison Monte-Carlo des estimateurs : EQM empirique vs BCR (éq. (14)/(16) du PDF).

    Attributes:
        methodes: méthodes comparées, dans l'ordre du tableau.
        n_simulations: nombre de tirages Monte-Carlo.
        P, M: dimensions de la config.
        gamma: paramètre de l'a priori Dirichlet (méthode `map`).
        eqm_moyen / eqm_std: EQM empirique moyenne et écart-type de
            ||alpha_estime - alpha_reel||^2 par méthode (indicé comme `methodes`).
        trace_bcr: moyenne de trace(BCR) = borne sur l'EQM sans contrainte (éq. (14)).
        trace_bcr_cont: moyenne de trace(BCR contrainte simplexe) (éq. (16)).
    """

    methodes: tuple[str, ...]
    n_simulations: int
    P: int
    M: int
    gamma: float
    eqm_moyen: np.ndarray
    eqm_std: np.ndarray
    trace_bcr: float
    trace_bcr_cont: float


def comparer_methodes(
    config: SimulationConfig,
    methodes: list[str] | tuple[str, ...] = METHODES_COMPARAISON,
    n_simulations: int = 200,
    gamma: float = 2.0,
    seed: int | None = None,
) -> ComparaisonMethodes:
    """Compare les estimateurs sur `n_simulations` tirages Monte-Carlo.

    À chaque tirage (H, alpha_reel, x), chaque méthode estime alpha et on
    accumule l'EQM empirique ||alpha_estime - alpha_reel||^2 ; on moyenne
    aussi trace(BCR) (éq. (14)) et trace(BCR contrainte) (éq. (16)) qui ne
    dépendent que du modèle. Un estimateur efficace a un EQM empirique proche
    de trace(BCR contrainte).

    `seed` optionnel : None = nouveaux tirages à chaque appel.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    dispos = methodes_disponibles()
    inconnues = [m for m in methodes if m not in dispos]
    if inconnues:
        raise ValueError(f"méthodes inconnues : {inconnues} (disponibles : {dispos})")
    rng = np.random.default_rng(seed)
    methodes = tuple(methodes)
    eqm_carre = np.zeros((n_simulations, len(methodes)))
    somme_bcr = 0.0
    somme_bcr_cont = 0.0
    for k in range(n_simulations):
        data = simulate(config, rng=rng)
        for j, methode in enumerate(methodes):
            a = estimate(data.H, data.x, method=methode, gamma=gamma)
            eqm_carre[k, j] = float(np.sum((a - data.alpha_reel) ** 2))
        somme_bcr += float(np.trace(cramer_rao_bound(data.H, data.h_r)))
        somme_bcr_cont += float(np.trace(cramer_rao_bound_contraint(data.H, data.h_r)))
    return ComparaisonMethodes(
        methodes=methodes,
        n_simulations=n_simulations,
        P=config.P,
        M=config.M,
        gamma=gamma,
        eqm_moyen=eqm_carre.mean(axis=0),
        eqm_std=eqm_carre.std(axis=0),
        trace_bcr=somme_bcr / n_simulations,
        trace_bcr_cont=somme_bcr_cont / n_simulations,
    )


@dataclass(frozen=True)
class OracleCapteurs:
    """Classement « oracle » des capteurs par EQM empirique de l'estimateur sans chacun.

    Sur chaque tirage Monte-Carlo (alpha_reel connu en simulation), on estime
    alpha avec `methode` en retirant un capteur i : l'EQM ||alpha_estime - alpha_reel||^2
    moyennée dit quel capteur est le plus redondant EN PRATIQUE (et non plus
    seulement en théorie via la BCR). Coûte n_simulations x M estimations.

    Attributes:
        methode: estimateur utilisé. n_simulations: nb de tirages.
        eqm_sans: EQM moyenne sans le capteur i (indicée 0..M-1) ; la plus petite
            = capteur à retirer. i_star: argmin, capteur recommandé.
    """

    methode: str
    n_simulations: int
    eqm_sans: np.ndarray
    i_star: int


def monte_carlo_oracle_capteurs(
    config: SimulationConfig,
    methode: str = "lstsq_simplexe",
    n_simulations: int = 50,
    gamma: float = 2.0,
    seed: int | None = None,
) -> OracleCapteurs:
    """Oracle Monte-Carlo : EQM empirique de `methode` sans chaque capteur.

    Contrairement au classement par BCR (théorique, ne dépend que de H et h_r),
    ce classement intègre le bruit et l'estimateur réel : c'est la « vérité
    terrain » du retrait. Coût : n_simulations x M estimations — réserver aux
    M modestes ou à peu de simulations.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    dispos = methodes_disponibles()
    if methode not in dispos:
        raise ValueError(f"méthode inconnue : {methode!r} (disponibles : {dispos})")
    rng = np.random.default_rng(seed)
    M = config.M
    somme_eqm = np.zeros(M)
    for _ in range(n_simulations):
        data = simulate(config, rng=rng)
        for i in range(M):
            masque = np.ones(M, dtype=bool)
            masque[i] = False
            a = estimate(data.H[masque], data.x[masque], method=methode, gamma=gamma)
            somme_eqm[i] += float(np.sum((a - data.alpha_reel) ** 2))
    eqm_sans = somme_eqm / n_simulations
    return OracleCapteurs(
        methode=methode,
        n_simulations=n_simulations,
        eqm_sans=eqm_sans,
        i_star=int(np.argmin(eqm_sans)),
    )
