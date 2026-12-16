"""Benchmark comparativo. Cada medición ocurre en un proceso nuevo y aislado.

Protocolo: 1 imagen por inferencia, 1 hilo, 50 de calentamiento, 200 medidas por
ronda y 5 rondas con el orden de variantes barajado (1.000 medidas por variante).
Uso:  python -m optimizacion.medir               todas las variantes
      python -m optimizacion.medir --solo-onnx   sin TensorFlow (equipo de despliegue)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR = RAIZ / "models"
CALENTAMIENTO, MEDIDAS, RONDAS = 50, 200, 5
VARIANTES = {
    "Keras original": "cnn_propia_original.keras",
    "ONNX FP32": "cnn_fp32.onnx",
    "ONNX INT8 dinámico": "cnn_int8_dinamico.onnx",
    "ONNX INT8 estático": "cnn_int8_estatico.onnx",
    "ONNX poda magnitud 50 %": "cnn_poda_magnitud.onnx",
    "ONNX poda magnitud 50 % + INT8": "cnn_poda_magnitud_int8.onnx",
    "ONNX poda estructurada 30 %": "cnn_poda_estructurada.onnx",
    "ONNX poda estructurada 30 % + INT8": "cnn_poda_estructurada_int8.onnx",
    "ONNX poda alineada": "cnn_poda_alineada.onnx",
    "ONNX poda alineada + INT8": "cnn_poda_alineada_int8.onnx",
}


def cargar(ruta: Path):
    """Devuelve una función imagen->probabilidades con 1 hilo."""
    if ruta.suffix == ".keras":
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        import keras
        m = keras.models.load_model(ruta, compile=False)
        f = tf.function(lambda x: m(x, training=False),
                        input_signature=[tf.TensorSpec((None, 28, 28, 1), tf.float32)])
        return lambda x: f(tf.constant(x)).numpy()
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    s = ort.InferenceSession(str(ruta), o, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"imagen": x})[0]


def memoria_mb() -> tuple[float, float]:
    import psutil
    m = psutil.Process().memory_info()
    if hasattr(m, "peak_wset"):
        pico = m.peak_wset
    else:
        import resource
        pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024)
    return m.rss / 2**20, pico / 2**20


def proceso_latencia(archivo: str) -> None:
    import numpy as np
    # Imágenes sintéticas: la latencia no depende del contenido y así el proceso
    # no carga el dataset en memoria.
    x = np.random.default_rng(0).integers(0, 256, (64, 1, 28, 28, 1)).astype(np.float32)
    f = cargar(DIR / archivo)
    for i in range(CALENTAMIENTO):
        f(x[i % 64])
    t = []
    for i in range(MEDIDAS):
        a = time.perf_counter_ns()
        f(x[i % 64])
        t.append((time.perf_counter_ns() - a) / 1e6)
    rss, pico = memoria_mb()
    print("@@" + json.dumps({"ms": t, "rss_mb": rss, "pico_mb": pico}))


def proceso_calidad(archivo: str, conjunto: str) -> None:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    from .datos import cargar_test, cargar_train_val
    if conjunto == "test":
        x, y = cargar_test()
    else:
        _, x, _, y = cargar_train_val()
    f = cargar(DIR / archivo)
    p = np.concatenate([f(x[i:i + 200].astype(np.float32)) for i in range(0, len(x), 200)])
    np.save(RAIZ / "data" / f"prob_{conjunto}_{archivo}.npy", p)
    print("@@" + json.dumps({"accuracy": float(accuracy_score(y, p.argmax(1))),
                             "f1_macro": float(f1_score(y, p.argmax(1), average="macro"))}))


def hijo(*args: str) -> dict:
    r = subprocess.run([sys.executable, "-m", "optimizacion.medir", *args], cwd=RAIZ,
                       capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONUTF8": "1"})
    lineas = [l for l in r.stdout.splitlines() if l.startswith("@@")]
    if not lineas:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(lineas[-1][2:])


def nombre_cpu() -> str:
    if sys.platform == "win32":
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for l in Path("/proc/cpuinfo").read_text().splitlines():
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    return platform.processor()


def main(solo_onnx: bool, salida: Path) -> None:
    import gzip
    from importlib import metadata

    import numpy as np
    import psutil
    variantes = {k: v for k, v in VARIANTES.items()
                 if (DIR / v).exists() and not (solo_onnx and v.endswith(".keras"))}
    ms = {k: [] for k in variantes}
    rss = {k: [] for k in variantes}
    pico = {k: [] for k in variantes}
    orden, azar = list(variantes), random.Random(42)
    for r in range(RONDAS):
        azar.shuffle(orden)
        for k in orden:
            d = hijo("--latencia", variantes[k])
            ms[k].append(d["ms"])
            rss[k].append(d["rss_mb"])
            pico[k].append(d["pico_mb"])
        print(f"ronda {r + 1}/{RONDAS}", flush=True)
    filas = []
    for k, archivo in variantes.items():
        bruto, todo = (DIR / archivo).read_bytes(), np.concatenate(ms[k])
        filas.append({
            "variante": k, "archivo": archivo,
            "tamano_mb": round(len(bruto) / 2**20, 3),
            "tamano_gzip_mb": round(len(gzip.compress(bruto)) / 2**20, 3),
            "latencia_media_ms": round(float(todo.mean()), 3),
            "latencia_p95_ms": round(float(np.percentile(todo, 95)), 3),
            "media_por_ronda_ms": [round(float(np.mean(m)), 3) for m in ms[k]],
            "ram_mb": round(float(np.median(rss[k])), 1),
            "ram_pico_mb": round(float(np.median(pico[k])), 1),
            "validacion": hijo("--calidad", archivo, "val"),
            "prueba": hijo("--calidad", archivo, "test"),
        })
        print(json.dumps(filas[-1], ensure_ascii=False), flush=True)
    paquetes = ["onnxruntime", "numpy"] + ([] if solo_onnx else ["tensorflow-cpu", "keras"])
    versiones = {}
    for p in paquetes:
        try:
            versiones[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versiones[p] = "no instalado"
    salida.write_text(json.dumps({
        "fecha": time.strftime("%Y-%m-%d %H:%M %z"),
        "hardware": {"cpu": nombre_cpu(), "nucleos_logicos": psutil.cpu_count(),
                     "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "gpu": "no usada"},
        "software": {"sistema": platform.platform(), "python": platform.python_version(),
                     **versiones},
        "protocolo": {"lote": 1, "hilos": 1, "calentamiento": CALENTAMIENTO,
                      "medidas_por_ronda": MEDIDAS, "rondas": RONDAS,
                      "total_por_variante": MEDIDAS * RONDAS,
                      "ram": "RSS del proceso completo, incluido Python y el runtime"},
        "resultados": filas}, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--latencia")
    p.add_argument("--calidad", nargs=2)
    p.add_argument("--solo-onnx", action="store_true")
    p.add_argument("--salida", type=Path, default=RAIZ / "resultados" / "benchmark.json")
    a = p.parse_args()
    if a.latencia:
        proceso_latencia(a.latencia)
    elif a.calidad:
        proceso_calidad(*a.calidad)
    else:
        main(a.solo_onnx, a.salida)
