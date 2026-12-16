"""Compara ONNX FP32 con Keras original sobre las 10.000 imágenes de prueba."""
import json
from pathlib import Path

import numpy as np

from .medir import DIR, RAIZ, VARIANTES, cargar

if __name__ == "__main__":
    import onnx

    d = RAIZ / "data"
    lee = lambda v: np.load(d / f"prob_test_{VARIANTES[v]}.npy")
    k = lee("Keras original")
    salida = {}
    for v in VARIANTES:
        p = lee(v)
        dif = np.abs(p - k)
        salida[v] = {"clases_distintas": int((p.argmax(1) != k.argmax(1)).sum()),
                     "dif_max_probabilidad": float(dif.max()),
                     "dif_media_probabilidad": float(dif.mean())}
    g = onnx.load(DIR / "cnn_fp32.onnx")
    forma = lambda t: [x.dim_param or x.dim_value for x in t.type.tensor_type.shape.dim]
    salida["_modelo_onnx"] = {
        "opset": g.opset_import[0].version, "ir": g.ir_version, "onnx": onnx.__version__,
        "entrada": [(t.name, forma(t)) for t in g.graph.input],
        "salida": [(t.name, forma(t)) for t in g.graph.output],
        "operadores": sorted({n.op_type for n in g.graph.node})}
    Path(RAIZ / "resultados" / "consistencia.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(salida, indent=2, ensure_ascii=False))
