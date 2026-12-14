"""Configuration pytest.

Chaque test tourne dans un répertoire temporaire contenant un config.toml
complet : le fichier de config étant la seule source de valeurs (plus de
défaut dans le code), les tests en ont besoin ; les options CLI des tests
surviennent par-dessus.
"""

import pytest
from config_base import CONFIG_BASE


@pytest.fixture(autouse=True)
def _cwd_avec_config(tmp_path, monkeypatch):
    """Chaque test tourne dans un répertoire temporaire contenant un config.toml
    complet (le fichier de config est la seule source de valeurs du programme)."""
    (tmp_path / "config.toml").write_text(CONFIG_BASE)
    monkeypatch.chdir(tmp_path)
