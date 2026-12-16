"""Guarda la primera imagen de prueba de cada clase (sin elegir por resultado)."""
import json
import sys
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from app.clases import CLASES_ES  # noqa: E402
from optimizacion.datos import cargar_test  # noqa: E402

x, y = cargar_test()
destino, indice = RAIZ / "tests" / "muestras", {}
for c, nombre in enumerate(CLASES_ES):
    i = int((y == c).argmax())
    archivo = f"clase_{c}.png"
    Image.fromarray(x[i, :, :, 0]).save(destino / archivo)
    indice[archivo] = {"clase_real": nombre, "indice_test": i}
(destino / "indice.json").write_text(
    json.dumps(indice, indent=2, ensure_ascii=False) + "\n", "utf-8")
