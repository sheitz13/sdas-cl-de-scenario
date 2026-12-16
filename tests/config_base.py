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
stats = 0
var_mc = 0
methodes = ["lstsq", "emv_newton"]
courbes = ["bcr_1p", "bcr_reel", "var", "biais"]
hist = 0
hist_m = 20

[affichage]
png = ""
fenetre = false
"""
