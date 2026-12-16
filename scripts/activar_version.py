"""Cambia la versión activa del modelo (actualización o reversión).

Uso: python scripts/activar_version.py            lista las versiones
     python scripts/activar_version.py v1.0.0     activa esa versión
Verifica el SHA-256 y una inferencia antes de escribir el registro. Después hay
que reiniciar el servicio.
"""
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from app import config  # noqa: E402
from app.modelo import Clasificador  # noqa: E402

ruta = config.DIR_MODELOS / "registro.json"
registro = json.loads(ruta.read_text("utf-8"))
if len(sys.argv) < 2:
    for v, d in registro["versiones"].items():
        print("*" if v == registro["activa"] else " ", v, d["variante"], d["archivo"])
    sys.exit()
nueva = sys.argv[1]
try:
    Clasificador(nueva)
except Exception as e:
    sys.exit(f"No se activó {nueva}: {e}")
anterior, registro["activa"] = registro["activa"], nueva
temporal = ruta.with_suffix(".tmp")
temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n", "utf-8")
os.replace(temporal, ruta)
print(f"Versión activa: {anterior} -> {nueva}. Reinicie el servicio.")
