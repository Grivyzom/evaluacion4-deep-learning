"""Configuración por variables de entorno. El servicio no requiere secretos."""
from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_MODELOS = Path(os.getenv("DIR_MODELOS", RAIZ / "models"))
# Vacío = usar la versión "activa" de models/registro.json
VERSION_MODELO = os.getenv("VERSION_MODELO", "")
MAX_BYTES = int(os.getenv("MAX_BYTES", 5 * 1024 * 1024))
MAX_PIXELES = int(os.getenv("MAX_PIXELES", 25_000_000))
MIN_LADO = int(os.getenv("MIN_LADO", 28))
UMBRAL_REVISION = float(os.getenv("UMBRAL_REVISION", 0.60))
HILOS = int(os.getenv("HILOS", 1))
FORMATOS = {"PNG", "JPEG", "WEBP"}
TIPOS_MIME = {"image/png", "image/jpeg", "image/webp"}
