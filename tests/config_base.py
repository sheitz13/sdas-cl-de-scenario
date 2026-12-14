"""Contenu TOML de base utilisé par les tests (config.toml complet, requis)."""

CONFIG_BASE = """\
[simulation]
P = 3
M = 10
beta = 2.0
modele = 1
dirichlet_alpha = 1.0
h0 = 1.0

[estimation]
methode = "lstsq_simplexe"
gamma = 2.0

[experiences]
mc = 0
capteurs = false
retirer = 0
critere = "h_r"
courbe_bcr = false
courbe_glouton = false
comparer = 0
oracle = 0
methodes = ["lstsq", "lstsq_simplexe", "emv_newton", "mcnl", "map"]

[affichage]
png = ""
fenetre = false
"""
