"""Génère les schémas illustrant la théorie de `theorie_retrait_capteurs.md`.

Lancer depuis la racine du projet :

    uv run python schemas/generer_schemas.py

Les figures sont écrites dans `schemas/*.png` (graine fixée pour la reproductibilité).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from sdas.capteurs import bcr_sans_capteur
from sdas.config import SimulationConfig
from sdas.estimation import estimate
from sdas.model import fisher_information
from sdas.simulation import SimulationData, simulate

DOSSIER = Path(__file__).parent
SEED = 42
CONFIG = SimulationConfig(P=3, M=10, beta=2.0)


def _sauvegarde(fig: plt.Figure, nom: str) -> None:
    chemin = DOSSIER / nom
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {chemin.name}")


def fig1_modele(data: SimulationData) -> None:
    """Schéma du modèle : H et alpha -> h_r = H·alpha -> mesures bruitées x."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def bloc(x: float, titre: str, contenu: str, largeur: float = 2.0) -> None:
        ax.add_patch(
            Rectangle((x, 1.2), largeur, 1.6, facecolor="lightsteelblue", edgecolor="black")
        )
        ax.text(x + largeur / 2, 3.05, titre, ha="center", fontsize=12, weight="bold")
        ax.text(x + largeur / 2, 2.0, contenu, ha="center", va="center", fontsize=9.5)

    def fleche(x1: float, x2: float, label: str) -> None:
        ax.add_patch(FancyArrowPatch((x1, 2.0), (x2, 2.0), arrowstyle="-|>", mutation_scale=18))
        ax.text((x1 + x2) / 2, 2.25, label, ha="center", fontsize=10, style="italic")

    bloc(0.3, "H (M x P)", "h[i,j] = h0[i] · U[i,j]^β\nU ~ U[0,1]")
    # simplexe pour alpha (P = 3) : triangle
    ax.add_patch(
        Polygon(
            [(3.6, 1.3), (5.3, 1.3), (4.45, 2.7)],
            closed=True,
            facecolor="moccasin",
            edgecolor="black",
        )
    )
    ax.text(4.45, 3.05, "α sur le simplexe", ha="center", fontsize=12, weight="bold")
    ax.text(4.45, 1.05, "α ≥ 0,  Σα = 1", ha="center", fontsize=9.5)
    p = data.alpha_reel
    pt = p[0] * np.array([3.6, 1.3]) + p[1] * np.array([5.3, 1.3]) + p[2] * np.array([4.45, 2.7])
    ax.plot(*pt, "o", color="red", markersize=8)
    ax.text(pt[0] + 0.08, pt[1] - 0.05, "α_réel", color="red", fontsize=9)

    fleche(2.35, 3.55, "")
    fleche(5.35, 5.95, "H·α")
    bloc(6.0, "h_r = H · α", "hauteur d'eau\nsans bruit (M valeurs)", largeur=2.2)
    fleche(8.25, 9.35, "x[i] ~ Exp(h_r[i])")
    bloc(9.4, "x (mesures)", "bruit exponentiel\nσ[i] = h_r[i]", largeur=2.2)
    ax.set_title("Modèle : combinaison convexe des scénarios + bruit de mesure", fontsize=13)
    _sauvegarde(fig, "fig1_modele.png")


def fig2_loi_beta() -> None:
    """Loi de V = U^beta pour plusieurs beta : forme des scénarios de référence."""
    rng = np.random.default_rng(SEED)
    betas = [0.2, 1.0, 5.0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, b in zip(axes, betas, strict=True):
        v = rng.uniform(0.0, 1.0, 200_000) ** b
        ax.hist(v, bins=120, density=True, color="steelblue", alpha=0.85)
        esperance = 1.0 / (b + 1.0)
        ax.axvline(esperance, color="red", ls="--", lw=1.5)
        align = "right" if esperance > 0.6 else "left"
        ax.text(
            esperance,
            ax.get_ylim()[1] * 0.9,
            f"E[V]=1/(β+1)={esperance:.3f} ",
            color="red",
            ha=align,
            fontsize=9,
        )
        ax.set_title(f"β = {b}")
        ax.set_xlabel("V = U^β")
    axes[0].set_ylabel("densité")
    fig.suptitle("Loi des h[i,j] = V^β : β petit -> valeurs proches de 1, β grand -> creux")
    _sauvegarde(fig, "fig2_loi_beta.png")


def fig3_fisher(data: SimulationData) -> None:
    """Information de Fisher : matrice I(alpha) et contribution de chaque capteur."""
    M = data.config.M
    mat_info = fisher_information(data.H, data.h_r)
    contrib = np.array([float(data.H[i] @ data.H[i]) / data.h_r[i] ** 2 for i in range(M)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    im = ax1.imshow(mat_info, cmap="viridis")
    ax1.set_title("I(α) = Hᵀ diag(1/h_r²) H")
    ax1.set_xlabel("scénario j")
    ax1.set_ylabel("scénario j'")
    for i in range(mat_info.shape[0]):
        for j in range(mat_info.shape[1]):
            ax1.text(
                j, i, f"{mat_info[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9
            )
    fig.colorbar(im, ax=ax1, shrink=0.8)

    ax2.bar(range(M), contrib, color="steelblue")
    ax2.axhline(
        contrib.sum(),
        color="red",
        ls="--",
        lw=1.5,
        label=f"Σ = trace(mat_info) = {contrib.sum():.2f}",
    )
    ax2.set_title("Contribution du capteur i :  ‖h_i‖² / h_r[i]²  (= rang-1 h_i h_iᵀ / h_r[i]²)")
    ax2.set_xlabel("capteur i")
    ax2.set_ylabel("contribution à trace(I)")
    ax2.legend()
    fig.suptitle("I(α) est une somme de contributions indépendantes, une par capteur")
    _sauvegarde(fig, "fig3_fisher.png")


def fig4_bcr_sans_capteur(data: SimulationData) -> None:
    """trace(BCR₋ᵢ) pour chaque capteur : le plus petit = capteur à retirer."""
    M = data.config.M
    BCR = np.linalg.inv(fisher_information(data.H, data.h_r))
    trace_base = float(np.trace(BCR))
    traces = np.array([float(np.trace(bcr_sans_capteur(data.H, data.h_r, i))) for i in range(M)])
    i_star = int(np.argmin(traces))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    couleurs = ["green" if i == i_star else "steelblue" for i in range(M)]
    ax.bar(range(M), traces, color=couleurs)
    ax.axhline(
        trace_base,
        color="red",
        ls="--",
        lw=1.5,
        label=f"trace(BCR) avec tous les capteurs = {trace_base:.4f}",
    )
    ax.annotate(
        f"capteur {i_star} à retirer\n(trace minimale = {traces[i_star]:.4f})",
        xy=(i_star, traces[i_star]),
        xytext=(i_star + 1.2, traces.max() * 0.97),
        arrowprops={"arrowstyle": "->"},
        fontsize=10,
        color="green",
    )
    ax.set_xlabel("capteur i retiré")
    ax.set_ylabel("trace(BCR₋ᵢ)")
    ax.set_title(
        "BCR après retrait de chaque capteur : on enlève celui qui garde la BCR la plus petite"
    )
    ax.legend()
    _sauvegarde(fig, "fig4_bcr_sans_capteur.png")


def fig5_var_h_r(data: SimulationData) -> None:
    """Variance de prédiction de la hauteur d'eau h_r sans le capteur i."""
    M = data.config.M
    H = data.H
    BCR = np.linalg.inv(fisher_information(H, data.h_r))
    var_base = float(np.trace(H @ BCR @ H.T))
    var_sans = np.array(
        [float(np.trace(H @ bcr_sans_capteur(data.H, data.h_r, i) @ H.T)) for i in range(M)]
    )
    i_star = int(np.argmin(var_sans))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    couleurs = ["green" if i == i_star else "darkorange" for i in range(M)]
    ax.bar(range(M), var_sans, color=couleurs)
    ax.axhline(
        var_base, color="red", ls="--", lw=1.5, label=f"avec tous les capteurs = {var_base:.4f}"
    )
    ax.annotate(
        f"capteur {i_star} à retirer\n(variance minimale = {var_sans[i_star]:.4f})",
        xy=(i_star, var_sans[i_star]),
        xytext=(i_star + 1.2, var_sans.max() * 0.97),
        arrowprops={"arrowstyle": "->"},
        fontsize=10,
        color="green",
    )
    ax.set_xlabel("capteur i retiré")
    ax.set_ylabel("trace(H · BCR₋ᵢ · Hᵀ)")
    ax.set_title(
        "Précision sur la hauteur d'eau h_r = H·α : variance de prédiction sans le capteur i"
    )
    ax.legend()
    _sauvegarde(fig, "fig5_var_h_r_sans_capteur.png")


def fig6_simplexe(data: SimulationData) -> None:
    """Le simplexe pour P = 3 : tirages de alpha, alpha_réel et alpha_estimé."""
    rng = np.random.default_rng(SEED)
    e1, e2, e3 = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.add_patch(
        Polygon([e1, e2, e3], closed=True, facecolor="moccasin", edgecolor="black", alpha=0.5)
    )
    ax.text(1.02, -0.03, "S1 (α=(1,0,0))", fontsize=10)
    ax.text(-0.28, 1.02, "S2 (α=(0,1,0))", fontsize=10)
    ax.text(-0.05, -0.09, "S3 (α=(0,0,1))", fontsize=10)

    echantillons = rng.dirichlet(np.ones(3), size=300)
    pts = echantillons @ np.array([e1, e2, e3])
    ax.scatter(
        pts[:, 0], pts[:, 1], s=8, alpha=0.4, color="gray", label="tirages Dirichlet(1) (uniforme)"
    )

    a_estime = estimate(data.H, data.x, method="lstsq_simplexe")
    for a, marqueur, couleur, label in [
        (data.alpha_reel, "*", "red", "α_réel"),
        (a_estime, "X", "blue", "α_estimé (MC simplexe)"),
    ]:
        pt = a @ np.array([e1, e2, e3])
        ax.scatter(
            *pt, marker=marqueur, s=180, color=couleur, edgecolor="black", label=label, zorder=5
        )
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.15, 1.15)
    ax.set_aspect("equal")
    ax.set_title("Le simplexe Δ₃ : α ≥ 0, α₁+α₂+α₃ = 1")
    ax.legend(loc="upper right", fontsize=9)
    _sauvegarde(fig, "fig6_simplexe.png")


def main() -> None:
    rng = np.random.default_rng(SEED)
    data = simulate(CONFIG, rng=rng)
    print("Génération des schémas dans", DOSSIER)
    fig1_modele(data)
    fig2_loi_beta()
    fig3_fisher(data)
    fig4_bcr_sans_capteur(data)
    fig5_var_h_r(data)
    fig6_simplexe(data)


if __name__ == "__main__":
    main()
