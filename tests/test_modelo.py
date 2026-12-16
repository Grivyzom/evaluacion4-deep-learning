"""Carga del artefacto, inferencia y control de versiones."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from app import config
from app.modelo import Clasificador

from .conftest import INDICE, MUESTRAS

REGISTRO = json.loads((config.DIR_MODELOS / "registro.json").read_text("utf-8"))


@pytest.mark.parametrize("version", REGISTRO["versiones"])
def test_cada_version_registrada_carga_e_infiere(version):
    m = Clasificador(version)
    p = m.predecir(np.zeros((2, 28, 28, 1), np.float32))
    assert p.shape == (2, 10)
    assert np.allclose(p.sum(axis=1), 1, atol=0.02)


def test_calidad_minima_en_muestras():
    """Control de humo: al menos 8 de 10 muestras fijas, una por clase."""
    m = Clasificador()
    from app.clases import CLASES_ES
    x = np.stack([np.asarray(Image.open(MUESTRAS / a), np.float32)[..., None] for a in INDICE])
    clases = [CLASES_ES[i] for i in m.predecir(x).argmax(1)]
    aciertos = sum(c == d["clase_real"] for c, d in zip(clases, INDICE.values()))
    assert aciertos >= 8


def test_rechaza_version_desconocida():
    with pytest.raises(RuntimeError, match="desconocida"):
        Clasificador("v99")


def test_rechaza_modelo_alterado(tmp_path, monkeypatch):
    shutil.copytree(config.DIR_MODELOS, tmp_path / "m",
                    ignore=shutil.ignore_patterns("*.keras"))
    archivo = REGISTRO["versiones"][REGISTRO["activa"]]["archivo"]
    with open(tmp_path / "m" / archivo, "ab") as f:
        f.write(b"x")
    monkeypatch.setattr(config, "DIR_MODELOS", tmp_path / "m")
    with pytest.raises(RuntimeError, match="SHA-256"):
        Clasificador()


def test_reversion_y_regreso(tmp_path):
    """Activa la versión estable anterior y luego vuelve, sobre una copia."""
    import os
    shutil.copytree(config.DIR_MODELOS, tmp_path / "m",
                    ignore=shutil.ignore_patterns("*.keras"))
    script = config.RAIZ / "scripts" / "activar_version.py"
    entorno = {**os.environ, "DIR_MODELOS": str(tmp_path / "m"), "PYTHONUTF8": "1"}
    activa = lambda: json.loads((tmp_path / "m" / "registro.json").read_text("utf-8"))["activa"]
    otra = next(v for v in REGISTRO["versiones"] if v != REGISTRO["activa"])
    for v in (otra, REGISTRO["activa"]):
        subprocess.run([sys.executable, str(script), v], check=True, env=entorno)
        assert activa() == v
    assert subprocess.run([sys.executable, str(script), "v99"], env=entorno).returncode != 0
    assert activa() == REGISTRO["activa"]
