"""Tests du fichier de configuration TOML (obligatoire) et de la priorité CLI > fichier."""

from pathlib import Path

import pytest
from config_base import CONFIG_BASE

from sdas.cli import main, parse_args
from sdas.config import CLES_REQUISES, charger_config


def test_config_racine_valide_et_complete():
    """Le config.toml fourni à la racine doit parser (pas de doublon TOML) et
    contenir toutes les clés requises."""
    racine = Path(__file__).resolve().parent.parent
    cfg = charger_config(racine / "config.toml")  # TOMLDecodeError si doublon
    manquantes = [c for c in CLES_REQUISES if c not in cfg]
    assert not manquantes, f"clés manquantes dans config.toml racine : {manquantes}"


def _ecrire_config(tmp_path, extra: str = "") -> None:
    (tmp_path / "config.toml").write_text(CONFIG_BASE + extra)


def test_charger_config_aplatit_les_sections(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[simulation]\nP = 10\nM = 100\n[affichage]\nfenetre = true\npng = "x.png"\n')
    cfg = charger_config(f)
    assert cfg == {"P": 10, "M": 100, "fenetre": True, "png": "x.png"}


def test_charger_config_erreurs(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[bidon]\nP = 3\n")
    with pytest.raises(ValueError, match="section inconnue"):
        charger_config(f)
    f.write_text("[simulation]\nZ = 3\n")
    with pytest.raises(ValueError, match="clé inconnue"):
        charger_config(f)


def test_sans_fichier_ni_config_erreur_claire(tmp_path, monkeypatch, capsys):
    vide = tmp_path / "vide"
    vide.mkdir()
    monkeypatch.chdir(vide)  # pas de config.toml ici
    with pytest.raises(SystemExit):
        parse_args([])
    assert "aucun fichier de configuration" in capsys.readouterr().err


def test_fichier_incomplet_erreur_cles_manquantes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text("[simulation]\nP = 10\nM = 100\n")
    with pytest.raises(SystemExit):
        parse_args([])
    assert "clés manquantes" in capsys.readouterr().err


def test_priorite_fichier_puis_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _ecrire_config(tmp_path, "[simulation]\nP = 10\nM = 100\nbeta = 5.0\n")
    # la section s'ajoute à la clé existante : on réécrit proprement
    (tmp_path / "config.toml").write_text(
        CONFIG_BASE.replace("P = 3", "P = 10")
        .replace("M = 10", "M = 100")
        .replace("beta = 2.0", "beta = 5.0")
    )
    args = parse_args([])  # charge config.toml automatiquement
    assert (args.P, args.M, args.beta) == (10, 100, 5.0)
    assert args.config == "config.toml"
    args = parse_args(["--P", "4"])  # la CLI écrase le fichier
    assert (args.P, args.M) == (4, 100)
    # --config explicite vers un autre fichier
    autre = tmp_path / "autre.toml"
    autre.write_text(CONFIG_BASE.replace("P = 3", "P = 7"))
    args = parse_args(["--config", str(autre)])
    assert args.P == 7
    assert args.config == str(autre)


def test_critere_invalide_dans_fichier_rejete(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text(
        CONFIG_BASE.replace('critere = "h_r"', 'critere = "bidon"')
    )
    with pytest.raises(SystemExit):
        parse_args([])


def test_main_avec_config_fichier(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    png = tmp_path / "courbe.png"
    (tmp_path / "config.toml").write_text(
        CONFIG_BASE.replace("P = 3", "P = 3")
        .replace("M = 10", "M = 6")
        .replace("courbe_glouton = false", "courbe_glouton = true")
        .replace('png = ""', f'png = "{png}"')
    )
    rc = main([])  # tout vient du fichier
    assert rc == 0
    assert png.exists() and png.stat().st_size > 0
    out = capsys.readouterr().out
    assert "fichier de config : config.toml" in out
    assert "Courbe BCR le long du retrait glouton" in out


def test_cli_ecrase_affichage_du_fichier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text(
        CONFIG_BASE.replace("comparer = 0", "comparer = 3").replace(
            "fenetre = false", "fenetre = true"
        )
    )
    # --no-fenetre (CLI) ecrase fenetre = true (fichier) : sortie PNG, pas de show()
    png = tmp_path / "comp.png"
    rc = main(["--png", str(png), "--no-fenetre"])
    assert rc == 0
    assert png.exists()


def test_plusieurs_figures_ne_s_ecrasent_pas(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text(
        CONFIG_BASE.replace("M = 10", "M = 6")
        .replace("courbe_glouton = false", "courbe_glouton = true")
        .replace("comparer = 0", "comparer = 3")
    )
    out = tmp_path / "fig.png"
    rc = main(["--png", str(out), "--methodes", "emv_newton"])
    assert rc == 0
    assert (tmp_path / "fig-courbe.png").exists()  # courbe glouton
    assert (tmp_path / "fig-comparer.png").exists()  # barres de comparaison
    assert not out.exists()  # le nom nu n'est pas utilisé quand il y a 2 figures
