"""Validación de archivos y conversión al tensor que espera el modelo.

Una imagen gris de 28x28 pasa intacta, por lo que el servicio recibe los mismos
píxeles que la Evaluación 3. El escalado 1/255 está dentro del propio modelo.
Para fotografías se imita el formato de Fashion-MNIST: gris, prenda clara sobre
fondo negro, recortada, centrada y con 28 píxeles en su lado mayor.
"""
from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class ErrorImagen(Exception):
    def __init__(self, estado: int, codigo: str, mensaje: str):
        super().__init__(mensaje)
        self.estado, self.codigo, self.mensaje = estado, codigo, mensaje


def validar_y_abrir(datos: bytes, tipo_mime: str | None) -> Image.Image:
    if not datos:
        raise ErrorImagen(400, "archivo_vacio", "El archivo está vacío.")
    if len(datos) > config.MAX_BYTES:
        raise ErrorImagen(413, "archivo_muy_grande",
                          f"El archivo supera {config.MAX_BYTES // 1024} KB.")
    if tipo_mime not in config.TIPOS_MIME:
        raise ErrorImagen(415, "tipo_no_permitido", "Solo se aceptan PNG, JPEG o WEBP.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            # El formato se decide por el contenido real, no por la extensión.
            img = Image.open(io.BytesIO(datos), formats=sorted(config.FORMATOS))
        ancho, alto = img.size
        if ancho * alto > config.MAX_PIXELES:
            raise ErrorImagen(413, "demasiados_pixeles", "La imagen tiene demasiados píxeles.")
        if min(ancho, alto) < config.MIN_LADO:
            raise ErrorImagen(422, "imagen_muy_pequena",
                              f"Cada lado debe medir al menos {config.MIN_LADO} píxeles.")
        img.load()
    except ErrorImagen:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError) as e:
        raise ErrorImagen(422, "imagen_invalida",
                          "El contenido no es una imagen PNG, JPEG o WEBP legible.") from e
    return img


def a_tensor(img: Image.Image) -> np.ndarray:
    """Devuelve float32 (1, 28, 28, 1) en el rango 0..255."""
    if img.mode == "L" and img.size == (28, 28):
        return np.asarray(img, np.float32).reshape(1, 28, 28, 1)

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        fondo = Image.new("RGBA", rgba.size, "white")
        img = Image.alpha_composite(fondo, rgba)
    gris = img.convert("L")
    gris.thumbnail((512, 512), Image.Resampling.LANCZOS)
    px = np.asarray(gris, np.float32)

    # El borde estima el color de fondo; si es claro se invierte.
    borde = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]])
    if np.median(borde) > 127:
        px, borde = 255.0 - px, 255.0 - borde
    px = np.clip(px - np.median(borde), 0, None)

    maximo = float(px.max())
    if maximo < 10:
        raise ErrorImagen(422, "imagen_sin_contenido",
                          "La imagen es uniforme: no se distingue ninguna prenda.")
    px *= 255.0 / maximo

    filas, cols = np.where(px > 25)
    px = px[filas.min():filas.max() + 1, cols.min():cols.max() + 1]
    alto, ancho = px.shape
    escala = 28 / max(alto, ancho)
    nuevo = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    prenda = Image.fromarray(px.astype(np.uint8)).resize(nuevo, Image.Resampling.LANCZOS)
    lienzo = Image.new("L", (28, 28), 0)
    lienzo.paste(prenda, ((28 - nuevo[0]) // 2, (28 - nuevo[1]) // 2))
    return np.asarray(lienzo, np.float32).reshape(1, 28, 28, 1)
