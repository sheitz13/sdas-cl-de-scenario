"""Expériences possibles dès maintenant, sans même choisir d'estimateur.

La borne de Cramér-Rao ne dépend que du modèle (H, h_r), pas de l'estimateur :
on peut donc déjà l'étudier, par exemple en la moyennant sur plusieurs tirages
(Monte-Carlo) pour voir son comportement en fonction de `beta`, `P`, `M`...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdas.capteurs import (
    CRITERES,
    chemin_glouton,
    classement_capteurs,
    courbe_bcr_sur_chemin,
    valeur_critere,
)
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
    alpha_reel: np.ndarray | None = None,
) -> tuple[
    list[tuple[int, float]],
    list[tuple[int, float]] | None,
    list[tuple[int, dict[str, dict[str, float]]]] | None,
]:
    """Courbes trace(BCR) (deux alpha) et variance/biais empiriques, le long du retrait glouton.

    Un seul parcours glouton (de M à P capteurs restants), piloté par `h_r0` et
    `critere` (le critère ne sert qu'au CHOIX des capteurs à retirer), produit
    toutes les courbes (O(M^2) classements). Le point alpha = 1/P ne sert QUE
    pour la BCR (indépendance des alphas) ; les estimateurs sont mesurés aux
    conditions réelles (alpha_reel). Les courbes BCR affichées sont des
    **trace(BCR)** — la seule grandeur directement comparable à la variance des
    estimateurs de alpha (éq. (14) : sum_p Var(alpha_hat_p) >= trace(BCR)) :

    - `points_bcr` : (m, trace(BCR) avec les m capteurs restants) évaluée avec
      `h_r0 = H @ (1/P)` — la BCR **indépendante de alpha** ;
    - `points_bcr_reel` : idem avec `h_r = H @ alpha_reel` sur le MÊME chemin,
      pour comparer les deux (None si `alpha_reel` non fourni) ;
    - `points_stats` : None si `n_bruits < 1`, sinon (m, {méthode: {"var",
      "se_var", "biais", "se_biais"}}) : à chaque étape, H, S et **alpha_reel
      sont fixés**, seuls les `n_bruits` tirages du bruit x ~ Exp((H@alpha_reel)[S])
      varient, d'où la variance PROPRE de l'estimateur aux conditions réelles :
      var      = E ||alpha_hat - E[alpha_hat]||^2  (= trace(Cov)),
      se_var   = ecart-type des var_k / sqrt(n_bruits)  (incertitude à 1σ sur var),
      biais    = ||E[alpha_hat] - alpha_reel||  (norme du VECTEUR de biais),
      se_biais = ecart-type des ||err_k|| / sqrt(n_bruits)  (incertitude à 1σ sur le biais).

    `alpha_reel` est requis dès que `n_bruits >= 1`. Coût :
    (M-P+1) x n_bruits x len(methodes) estimations + le parcours glouton.
    """
    if n_bruits < 0:
        raise ValueError("n_bruits doit être >= 0 (0 = pas de variance empirique)")
    if critere not in CRITERES:
        raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")
    M, P = H.shape
    rng = np.random.default_rng(seed)
    methodes = tuple(methodes)
    alpha_1p = np.full(P, 1.0 / P)
    h_r0 = np.clip(H @ alpha_1p, 1e-12, None)  # BCR indépendante de alpha
    if alpha_reel is None:
        if n_bruits >= 1:
            raise ValueError("alpha_reel est requis pour mesurer la variance (n_bruits >= 1)")
        h_r_reel = None
    else:
        alpha_reel = np.asarray(alpha_reel, dtype=float)
        if alpha_reel.shape != (P,):
            raise ValueError(f"alpha_reel doit être de taille P={P}")
        h_r_reel = np.clip(H @ alpha_reel, 1e-12, None)

    def stats_etape(restants: list[int]) -> dict[str, dict[str, float]]:
        H_s = H[restants]
        h_s = h_r_reel[restants]  # bruit aux conditions réelles (alpha_reel)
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
            biais = float(np.linalg.norm(moy - alpha_reel))  # norme du vecteur de biais
            # incertitude à 1σ sur le biais : ecart-type des normes d'erreur / sqrt(K)
            err_k = np.linalg.norm(arr - alpha_reel, axis=1)
            se_biais = float(err_k.std() / np.sqrt(n_bruits))
            out[m] = {"var": var, "se_var": se_var, "biais": biais, "se_biais": se_biais}
        return out

    # un seul chemin glouton (piloté par h_r0 et le critère), évalué pour chaque h_r
    # en trace(BCR) : grandeur affichée (comparable à la variance de alpha_hat, éq. (14))
    chemin = chemin_glouton(H, h_r0, critere=critere)
    points_bcr = courbe_bcr_sur_chemin(H, chemin, h_r0, "trace")
    points_bcr_reel = (
        courbe_bcr_sur_chemin(H, chemin, h_r_reel, "trace") if h_r_reel is not None else None
    )
    points_stats = [(len(s), stats_etape(s)) for s in chemin] if n_bruits >= 1 else None
    return points_bcr, points_bcr_reel, points_stats


@dataclass(frozen=True)
class HistogrammeBCR:
    """Histogramme de trace(BCR) à m capteurs fixés, sur des tirages de alpha.

    Attributes:
        m: nombre de capteurs restants (sous-ensemble du chemin glouton).
        sous_ensemble: indices (dans H) des m capteurs retenus.
        bcr_1p: trace(BCR) au point alpha = 1/P sur ce sous-ensemble (référence).
        valeurs: trace(BCR) pour chaque alpha tiré ~ Dirichlet(dirichlet_alpha).
        dirichlet_alpha: concentration de la loi de alpha.
        n_tirages: nombre de tirages de alpha.
    """

    m: int
    sous_ensemble: list[int]
    bcr_1p: float
    valeurs: np.ndarray
    dirichlet_alpha: float
    n_tirages: int


def histogramme_bcr_alpha(
    H: np.ndarray,
    critere: str = "h_r",
    m: int = 20,
    dirichlet_alpha: float = 1.0,
    n_tirages: int = 1000,
    seed: int | None = None,
) -> HistogrammeBCR:
    """Histogramme de trace(BCR) à m capteurs fixés, comparé au point alpha = 1/P.

    Le sous-ensemble de m capteurs est celui du chemin de retrait glouton
    (piloté par h_r0 = H @ (1/P) et `critere`) à l'étape m — le même que le
    graphe trace(BCR) vs nb de capteurs, dont la BCR ET le retrait sont
    optimisés sur alpha = 1/P. On tire ensuite `n_tirages` alphas
    ~ Dirichlet(dirichlet_alpha) (la loi de alpha_reel) et on calcule
    trace(BCR(H[S], (H @ alpha)[S])) pour chacun : même H, même sous-ensemble,
    seul alpha varie. La question : le point alpha = 1/P (sur lequel la BCR et
    le retrait sont optimisés) est-il représentatif de la BCR obtenue pour un
    alpha quelconque ? Retourne la référence bcr_1p et les n_tirages valeurs.
    """
    if n_tirages < 1:
        raise ValueError("n_tirages doit être >= 1")
    if critere not in CRITERES:
        raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")
    M, P = H.shape
    if not P <= m <= M:
        raise ValueError(f"m={m} invalide : il faut P <= m <= M (P={P}, M={M})")
    rng = np.random.default_rng(seed)
    alpha_1p = np.full(P, 1.0 / P)
    h_r0 = np.clip(H @ alpha_1p, 1e-12, None)
    chemin = chemin_glouton(H, h_r0, critere=critere)
    sous_ensemble = chemin[M - m]  # chemin[k] : M - k capteurs restants
    S = np.asarray(sous_ensemble)
    bcr_1p = valeur_critere(H, cramer_rao_bound(H[S], h_r0[S]), "trace")
    valeurs = np.empty(n_tirages)
    for k in range(n_tirages):
        alpha = rng.dirichlet(np.full(P, dirichlet_alpha))
        h_r_a = np.clip(H @ alpha, 1e-12, None)
        valeurs[k] = valeur_critere(H, cramer_rao_bound(H[S], h_r_a[S]), "trace")
    return HistogrammeBCR(
        m=m,
        sous_ensemble=sous_ensemble,
        bcr_1p=bcr_1p,
        valeurs=valeurs,
        dirichlet_alpha=dirichlet_alpha,
        n_tirages=n_tirages,
    )
