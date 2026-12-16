"""Control de calidad del modelo activo: accuracy y F1 macro >= 0,90 en prueba.

Se usa en la integración continua como compuerta, no para ajustar el modelo.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.modelo import Clasificador  # noqa: E402
from optimizacion.datos import cargar_test  # noqa: E402

m = Clasificador()
x, y = cargar_test()
p = np.concatenate([m.predecir(x[i:i + 200].astype(np.float32)) for i in range(0, 10000, 200)])
acc, f1 = accuracy_score(y, p.argmax(1)), f1_score(y, p.argmax(1), average="macro")
print(f"Modelo {m.version} ({m.variante}): accuracy={acc:.4f}  f1_macro={f1:.4f}")
sys.exit(0 if acc >= 0.90 and f1 >= 0.90 else "Calidad bajo el mínimo de 0,90")
