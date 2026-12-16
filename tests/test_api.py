"""Solicitudes válidas, inválidas y registro de eventos."""
import io
import json
import logging

import numpy as np
import pytest
from PIL import Image, ImageOps

from app import config
from app.clases import CLASES_ES

from .conftest import INDICE, MUESTRAS, a_bytes


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_pagina_web(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "Clasificador de prendas" in r.text


@pytest.mark.parametrize("archivo", INDICE)
def test_imagen_valida_de_cada_clase(enviar, archivo):
    r = enviar((MUESTRAS / archivo).read_bytes())
    d = r.json()
    assert r.status_code == 200
    assert d["clase"] in CLASES_ES and 0 <= d["confianza"] <= 1
    assert len(d["top3"]) == 3 and d["top3"][0]["clase"] == d["clase"]
    assert d["requiere_revision"] == (d["confianza"] < config.UMBRAL_REVISION)
    assert r.headers["X-Id-Solicitud"] == d["id_solicitud"]


@pytest.mark.parametrize("formato,tipo", [("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_foto_en_color_con_fondo_blanco(enviar, formato, tipo):
    """Un pantalón ampliado, invertido y en RGB debe reconocerse igual."""
    gris = Image.open(MUESTRAS / "clase_1.png").resize((600, 600), Image.Resampling.BICUBIC)
    foto = ImageOps.expand(ImageOps.invert(gris).convert("RGB"), 90, "white")
    r = enviar(a_bytes(foto, formato), tipo)
    assert r.status_code == 200 and r.json()["clase"] == "Pantalón"


def test_png_transparente(enviar):
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    img.paste((30, 60, 120, 255), (60, 30, 140, 170))
    assert enviar(a_bytes(img)).status_code == 200


PNG = (MUESTRAS / "clase_0.png").read_bytes()
INVALIDAS = {
    "texto_renombrado": (b"esto no es una imagen", "image/png", 422, "imagen_invalida"),
    "png_truncado": (PNG[:len(PNG) // 2], "image/png", 422, "imagen_invalida"),
    "pdf": (b"%PDF-1.4", "application/pdf", 415, "tipo_no_permitido"),
    "gif_disfrazado": (a_bytes(Image.new("L", (40, 40)), "GIF"), "image/png", 422,
                       "imagen_invalida"),
    "vacio": (b"", "image/png", 400, "archivo_vacio"),
    "muy_grande": (b"0" * (config.MAX_BYTES + 1), "image/png", 413, "archivo_muy_grande"),
    "enorme": (b"0" * (config.MAX_BYTES + 100_000), "image/png", 413, "archivo_muy_grande"),
    "muy_pequena": (a_bytes(Image.new("L", (10, 10), 200)), "image/png", 422,
                    "imagen_muy_pequena"),
    "uniforme": (a_bytes(Image.new("RGB", (100, 100), "white")), "image/png", 422,
                 "imagen_sin_contenido"),
    "muchos_pixeles": (a_bytes(Image.new("1", (6000, 6000))), "image/png", 413,
                       "demasiados_pixeles"),
}


@pytest.mark.parametrize("caso", INVALIDAS)
def test_entrada_invalida(enviar, caso):
    datos, tipo, estado, codigo = INVALIDAS[caso]
    r = enviar(datos, tipo)
    assert (r.status_code, r.json()["error"]["codigo"]) == (estado, codigo)


def test_exige_content_length(cliente):
    r = cliente.post("/predecir", content=iter([b"abc"]))
    assert r.status_code == 411


def test_sin_archivo(cliente):
    r = cliente.post("/predecir", data={"otro": "campo"})
    assert r.status_code == 422 and r.json()["error"]["codigo"] == "solicitud_invalida"


def test_el_servicio_sigue_activo_tras_un_error(cliente, enviar):
    enviar(b"basura")
    assert cliente.get("/salud").status_code == 200
    assert enviar(PNG).status_code == 200


def test_error_interno_no_expone_detalles(cliente, enviar, monkeypatch):
    def falla(_):
        raise RuntimeError("ruta/secreta")
    monkeypatch.setattr(cliente.app.state.modelo, "predecir", falla)
    r = enviar(PNG)
    assert r.status_code == 500 and "secreta" not in r.text


def test_preprocesamiento_equivalente_a_la_evaluacion_3():
    """Una imagen de 28x28 en gris llega al modelo con los mismos píxeles."""
    from app.preprocesamiento import a_tensor, validar_y_abrir
    original = np.asarray(Image.open(MUESTRAS / "clase_9.png"))
    t = a_tensor(validar_y_abrir((MUESTRAS / "clase_9.png").read_bytes(), "image/png"))
    assert t.dtype == np.float32 and np.array_equal(t[0, :, :, 0], original)


def test_el_registro_no_incluye_nombre_ni_imagen(enviar):
    salida = io.StringIO()
    manejador, logger = logging.StreamHandler(salida), logging.getLogger("clasificador")
    logger.addHandler(manejador)
    try:
        enviar(PNG, nombre="foto_privada.png")
    finally:
        logger.removeHandler(manejador)
    assert "foto_privada" not in salida.getvalue()
    evento = json.loads(salida.getvalue().splitlines()[-1])
    assert evento["evento"] == "solicitud" and evento["estado"] == 200 and evento["ms"] > 0
