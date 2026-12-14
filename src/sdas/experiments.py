"""Expériences possibles dès maintenant, sans même choisir d'estimateur.

La borne de Cramér-Rao ne dépend que du modèle (H, h_r), pas de l'estimateur :
on peut donc déjà l'étudier, par exemple en la moyennant sur plusieurs tirages
(Monte-Carlo) pour voir son comportement en fonction de `beta`, `P`, `M`...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdas.capteurs import CRITERES, classement_capteurs, valeur_critere
from sdas.config import SimulationConfig
from sdas.estimation import estimate, methodes_disponibles
from sdas.model import cramer_rao_bound, cramer_rao_bound_contraint
from sdas.simulation import simulate

METHODES_COMPARAISON = ("lstsq", "emv_newton")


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
    """Comparaison Monte-Carlo des estimateurs : EQM, biais, variance vs BCR (éq. (14)/(16) du PDF).

    Attributes:
        methodes: méthodes comparées, dans l'ordre du tableau.
        n_simulations: nombre de tirages Monte-Carlo.
        P, M: dimensions de la config.
        gamma: paramètre de l'a priori Dirichlet (méthode `map`).
        eqm_moyen / eqm_std: EQM empirique moyenne et écart-type de
            ||alpha_estime - alpha_reel||^2 par méthode (indicé comme `methodes`).
        biais: par méthode, E[alpha_estime - alpha_reel] (vecteur P) — l'espérance
            de l'erreur = le biais de l'estimateur.
        variance_err: par méthode, Var(alpha_estime - alpha_reel) par composante
            (vecteur P). On a EQM = sum(variance_err) + sum(biais^2).
        trace_bcr: moyenne de trace(BCR) = borne sur l'EQM sans contrainte (éq. (14)).
        trace_bcr_cont: moyenne de trace(BCR contrainte simplexe) (éq. (16)) — borne
            sur la variance quand sum alpha = 1.
    """

    methodes: tuple[str, ...]
    n_simulations: int
    P: int
    M: int
    gamma: float
    eqm_moyen: np.ndarray
    eqm_std: np.ndarray
    biais: dict[str, np.ndarray]
    variance_err: dict[str, np.ndarray]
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

    À chaque tirage (H, alpha_reel, x), chaque méthode estime alpha ; on
    accumule l'erreur err = alpha_estime - alpha_reel, d'où :
    biais = E[err] (espérance de l'erreur = biais de l'estimateur),
    variance_err = Var(err) par composante, et EQM = ||err||^2 = sum(Var) + sum(biais^2).
    On moyenne aussi trace(BCR) (éq. (14)) et trace(BCR contrainte) (éq. (16)) qui
    ne dépendent que du modèle : la variance de l'erreur se compare à trace(BCR).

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
    P = config.P
    eqm_carre = np.zeros((n_simulations, len(methodes)))
    somme_err = {m: np.zeros(P) for m in methodes}
    somme_err2 = {m: np.zeros(P) for m in methodes}
    somme_bcr = 0.0
    somme_bcr_cont = 0.0
    for k in range(n_simulations):
        data = simulate(config, rng=rng)
        for j, methode in enumerate(methodes):
            a = estimate(data.H, data.x, method=methode, gamma=gamma)
            err = a - data.alpha_reel
            eqm_carre[k, j] = float(err @ err)
            somme_err[methode] += err
            somme_err2[methode] += err**2
        somme_bcr += float(np.trace(cramer_rao_bound(data.H, data.h_r)))
        somme_bcr_cont += float(np.trace(cramer_rao_bound_contraint(data.H, data.h_r)))
    biais = {m: somme_err[m] / n_simulations for m in methodes}
    variance_err = {m: somme_err2[m] / n_simulations - biais[m] ** 2 for m in methodes}
    return ComparaisonMethodes(
        methodes=methodes,
        n_simulations=n_simulations,
        P=P,
        M=config.M,
        gamma=gamma,
        eqm_moyen=eqm_carre.mean(axis=0),
        eqm_std=eqm_carre.std(axis=0),
        biais=biais,
        variance_err=variance_err,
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


@dataclass(frozen=True)
class StatsMonteCarlo:
    """Statistiques Monte-Carlo des estimateurs, alpha_reel étant FIXÉ.

    alpha_reel fixé (uniforme 1/P) : à chaque tirage, seuls H et x varient,
    donc E[alpha_hat] et Var(alpha_hat) mesurent la dispersion propre de
    l'ESTIMATEUR, directement comparable à la BCR (éq. (13)-(14) du PDF :
    Var(alpha_hat_p) >= E[BCR]_pp).

    Attributes:
        methodes: estimateurs comparés. n_simulations: nb de tirages.
        P, M: dimensions. alpha_reel: valeur fixée de alpha.
        esperance / variance / eqm: par méthode, E[alpha_hat] (P,),
            diag de la covariance empirique (P,), EQM scalaire.
        bcr_moyenne: E[BCR] sur les tirages (P x P, indépendante de la méthode).
    """

    methodes: tuple[str, ...]
    n_simulations: int
    P: int
    M: int
    alpha_reel: np.ndarray
    esperance: dict[str, np.ndarray]
    variance: dict[str, np.ndarray]
    eqm: dict[str, float]
    bcr_moyenne: np.ndarray


def monte_carlo_stats(
    config: SimulationConfig,
    methodes: tuple[str, ...] | list[str] = ("lstsq", "emv_newton"),
    n_simulations: int = 200,
    gamma: float = 2.0,
    seed: int | None = None,
) -> StatsMonteCarlo:
    """Espérance, variance et EQM empiriques des estimateurs, vs BCR moyenne.

    `alpha_reel` est fixé à (1/P, ..., 1/P) : on mesure la variance de
    l'estimateur lui-même (et non la dispersion de la loi de alpha_reel),
    que l'on compare à E[BCR] (éq. (14) : Var(alpha_hat_p) >= [BCR]_pp).
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    dispos = methodes_disponibles()
    inconnues = [m for m in methodes if m not in dispos]
    if inconnues:
        raise ValueError(f"méthodes inconnues : {inconnues} (disponibles : {dispos})")
    rng = np.random.default_rng(seed)
    methodes = tuple(methodes)
    P = config.P
    alpha_reel = np.full(P, 1.0 / P)
    somme_a = {m: np.zeros(P) for m in methodes}
    somme_a2 = {m: np.zeros(P) for m in methodes}  # pour la variance
    somme_eqm = {m: 0.0 for m in methodes}
    somme_bcr = np.zeros((P, P))
    for _ in range(n_simulations):
        data = simulate(config, rng=rng, alpha_reel=alpha_reel)
        somme_bcr += cramer_rao_bound(data.H, data.h_r)
        for m in methodes:
            a = estimate(data.H, data.x, method=m, gamma=gamma)
            somme_a[m] += a
            somme_a2[m] += a**2
            somme_eqm[m] += float(np.sum((a - alpha_reel) ** 2))
    esperance = {m: somme_a[m] / n_simulations for m in methodes}
    variance = {m: somme_a2[m] / n_simulations - esperance[m] ** 2 for m in methodes}
    return StatsMonteCarlo(
        methodes=methodes,
        n_simulations=n_simulations,
        P=P,
        M=config.M,
        alpha_reel=alpha_reel,
        esperance=esperance,
        variance=variance,
        eqm={m: somme_eqm[m] / n_simulations for m in methodes},
        bcr_moyenne=somme_bcr / n_simulations,
    )


def courbe_bcr_et_variance_glouton(
    H: np.ndarray,
    critere: str = "h_r",
    methodes: tuple[str, ...] = ("lstsq", "emv_newton"),
    n_bruits: int = 20,
    seed: int | None = None,
) -> tuple[list[tuple[int, float]], list[tuple[int, dict[str, dict[str, float]]]], np.ndarray]:
    """Courbe BCR, variance ET biais empiriques de l'estimateur le long du retrait glouton.

    Un seul parcours glouton (de M à P capteurs restants) produit les trois
    courbes, pour rester en O(M^2) classements :

    - `points_bcr` : (m, critère BCR avec les m capteurs restants), comme
      `courbe_bcr_gloutonne` ;
    - `points_stats` : (m, {méthode: {"var": ..., "biais": ...}}), calculés avec
      `n_bruits` tirages du bruit x ~ Exp(h_r[S]) à chaque étape (H et le
      sous-ensemble S fixés, alpha_reel fixé à 1/P) :
      var   = E ||alpha_hat - E[alpha_hat]||^2  (variance propre de l'estimateur),
      biais = ||E[alpha_hat] - alpha_reel||     (espérance de l'erreur).

    alpha_reel est fixé à (1/P, ..., 1/P) pour mesurer variance et biais propres
    de l'estimateur (comparables à la BCR), pas la dispersion de alpha_reel.
    Coût : (M-P+1) x n_bruits x len(methodes) estimations + le parcours glouton.
    """
    if n_bruits < 1:
        raise ValueError("n_bruits doit être >= 1")
    if critere not in CRITERES:
        raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")
    M, P = H.shape
    rng = np.random.default_rng(seed)
    methodes = tuple(methodes)
    alpha_reel = np.full(P, 1.0 / P)
    h_r = np.clip(H @ alpha_reel, 1e-12, None)

    def stats_etape(restants: list[int]) -> dict[str, dict[str, float]]:
        H_s = H[restants]
        h_s = h_r[restants]
        estims: dict[str, list[np.ndarray]] = {m: [] for m in methodes}
        for _ in range(n_bruits):
            x = rng.exponential(scale=h_s)
            for m in methodes:
                estims[m].append(estimate(H_s, x, method=m))
        out = {}
        for m in methodes:
            arr = np.array(estims[m])  # (n_bruits, P)
            moy = arr.mean(axis=0)
            var_k = np.sum((arr - moy) ** 2, axis=1)  # variance totale par tirage
            var = float(var_k.mean())
            se_var = float(var_k.std() / np.sqrt(n_bruits))  # erreur standard de la variance
            biais = float(np.linalg.norm(moy - alpha_reel))
            out[m] = {"var": var, "se_var": se_var, "biais": biais}
        return out

    restants = list(range(M))
    points_bcr = [(M, valeur_critere(H, cramer_rao_bound(H, h_r), critere))]
    points_stats = [(M, stats_etape(restants))]
    while len(restants) > P:
        i_local = classement_capteurs(H[restants], h_r[restants], critere=critere).i_star
        del restants[i_local]
        m = len(restants)
        bcr = cramer_rao_bound(H[restants], h_r[restants])
        points_bcr.append((m, valeur_critere(H, bcr, critere)))  # critère avec H complet
        points_stats.append((m, stats_etape(restants)))
    return points_bcr, points_stats, alpha_reel
