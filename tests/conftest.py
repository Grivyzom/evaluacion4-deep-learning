import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

MUESTRAS = Path(__file__).parent / "muestras"
INDICE = json.loads((MUESTRAS / "indice.json").read_text("utf-8"))


@pytest.fixture(scope="session")
def cliente():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def enviar(cliente):
    def _enviar(datos: bytes, tipo="image/png", nombre="x.png"):
        return cliente.post("/predecir", files={"archivo": (nombre, datos, tipo)})
    return _enviar


def a_bytes(img: Image.Image, formato="PNG") -> bytes:
    b = io.BytesIO()
    img.save(b, formato)
    return b.getvalue()
