"""F1 por clase y prueba de McNemar exacta: original frente a producción, en prueba."""
import json
from math import comb
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from app.clases import CLASES_ES

from .datos import cargar_test

RAIZ = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    _, y = cargar_test()
    a, b = (np.load(RAIZ / "data" / f"prob_test_{n}.npy").argmax(1)
            for n in ("cnn_propia_original.keras", "cnn_poda_magnitud_int8.onnx"))
    solo_a, solo_b = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    n, k = solo_a + solo_b, min(solo_a, solo_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    r = {"f1_por_clase": {c: {"original": round(float(u), 4), "produccion": round(float(v), 4)}
                          for c, u, v in zip(CLASES_ES, f1_score(y, a, average=None),
                                             f1_score(y, b, average=None))},
         "mcnemar": {"solo_acierta_original": solo_a, "solo_acierta_produccion": solo_b,
                     "p_valor": round(p, 4)},
         "matriz_confusion_produccion": confusion_matrix(y, b).tolist()}
    (RAIZ / "resultados" / "analisis.json").write_text(
        json.dumps(r, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "matriz_confusion_produccion"},
                     ensure_ascii=False))
