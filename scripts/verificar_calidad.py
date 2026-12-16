"""Control de calidad de cada versión registrada: accuracy y F1 macro >= 0,90 en prueba.

Se usa en la integración continua como compuerta, no para ajustar el modelo.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.modelo import Clasificador  # noqa: E402
from optimizacion.datos import cargar_test  # noqa: E402

x, y = cargar_test()
registro = json.loads((config.DIR_MODELOS / "registro.json").read_text("utf-8"))
aprobado = True
for version in registro["versiones"]:
    m = Clasificador(version)
    p = np.concatenate([m.predecir(x[i:i + 200].astype(np.float32)).argmax(1)
                        for i in range(0, len(x), 200)])
    acc, f1 = accuracy_score(y, p), f1_score(y, p, average="macro")
    aprobado &= acc >= 0.90 and f1 >= 0.90
    activa = " [activa]" if version == registro["activa"] else ""
    print(f"{version}{activa} {m.variante}: accuracy={acc:.4f}  f1_macro={f1:.4f}")
sys.exit(0 if aprobado else "Calidad bajo el mínimo de 0,90")
