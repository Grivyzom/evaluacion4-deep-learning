"""Selecciona el artefacto de producción usando solo métricas de VALIDACIÓN.

Requisitos: accuracy a no más de 1,0 punto del original, F1 macro >= 0,90 y
p95 <= 10 ms.

Regla inicial (fijada antes del benchmark): entre las que cumplen, menor p95.
Regla final: entre las que quedan a 0,2 puntos o menos de la mejor accuracy,
menor p95. Se cambió al ver que TODAS las variantes están muy por debajo de los
10 ms: la regla inicial cedía cerca de un punto de calidad por menos de 0,1 ms,
que el usuario no percibe. Se imprimen ambas para que el cambio sea verificable.
"""
import json
from pathlib import Path

CAIDA_MAX, F1_MIN, P95_MAX, MARGEN = 0.010, 0.90, 10.0, 0.002


def seleccionar(filas: list[dict]) -> dict:
    acc = lambda f: f["validacion"]["accuracy"]
    ref = next(f for f in filas if f["variante"] == "Keras original")
    aptas = [f for f in filas if f["archivo"].endswith(".onnx")
             and acc(ref) - acc(f) <= CAIDA_MAX + 1e-9
             and f["validacion"]["f1_macro"] >= F1_MIN and f["latencia_p95_ms"] <= P95_MAX]
    p95 = lambda f: f["latencia_p95_ms"]
    mejor = max(map(acc, aptas))
    return {"cumplen": [f["variante"] for f in aptas],
            "regla_inicial": min(aptas, key=p95)["variante"],
            "regla_final": min((f for f in aptas if mejor - acc(f) <= MARGEN + 1e-9),
                               key=p95)["variante"]}


if __name__ == "__main__":
    dir_res = Path(__file__).resolve().parents[1] / "resultados"
    r = seleccionar(json.loads((dir_res / "benchmark.json").read_text("utf-8"))["resultados"])
    texto = json.dumps(r, indent=2, ensure_ascii=False)
    (dir_res / "seleccion.json").write_text(texto, "utf-8")
    print(texto)
