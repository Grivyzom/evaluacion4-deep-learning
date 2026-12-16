"""Prueba el servicio EN EJECUCIÓN por HTTP: disponibilidad, 10 válidas y 4 inválidas.

Uso: python scripts/probar_servicio.py [http://127.0.0.1:8000] [salida.json]
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
SALIDA = Path(sys.argv[2]) if len(sys.argv) > 2 else RAIZ / "resultados" / "pruebas_servicio.json"
M = RAIZ / "tests" / "muestras"


def esperar_salud(segundos=30):
    limite = time.time() + segundos
    while True:
        try:
            with urllib.request.urlopen(URL + "/salud", timeout=5) as r:
                return r.status, json.load(r)
        except OSError as e:
            if time.time() > limite:
                sys.exit(f"El servicio no responde en {URL}: {e}")
            time.sleep(0.5)


def enviar(datos: bytes, tipo: str):
    b = "----frontera"
    cuerpo = (f'--{b}\r\nContent-Disposition: form-data; name="archivo"; filename="prueba"\r\n'
              f"Content-Type: {tipo}\r\n\r\n").encode() + datos + f"\r\n--{b}--\r\n".encode()
    s = urllib.request.Request(URL + "/predecir", cuerpo,
                               {"Content-Type": f"multipart/form-data; boundary={b}"})
    inicio = time.perf_counter()
    try:
        with urllib.request.urlopen(s, timeout=30) as r:
            estado, texto = r.status, r.read()
    except urllib.error.HTTPError as e:
        estado, texto = e.code, e.read()
    return estado, json.loads(texto), round((time.perf_counter() - inicio) * 1000, 2)


estado, salud = esperar_salud()
print("GET /salud ->", estado, salud)
informe = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S %z"), "url": URL, "salud": salud,
           "validas": [], "invalidas": []}
fallos = 0
for archivo, d in json.loads((M / "indice.json").read_text("utf-8")).items():
    e, r, ms = enviar((M / archivo).read_bytes(), "image/png")
    fallos += e != 200
    fila = {"archivo": archivo, "indice_test": d["indice_test"], "real": d["clase_real"],
            "estado": e, "prediccion": r.get("clase"), "confianza": r.get("confianza"),
            "correcta": r.get("clase") == d["clase_real"], "respuesta_ms": ms}
    informe["validas"].append(fila)
    print(fila)
png = (M / "clase_0.png").read_bytes()
for caso, datos, tipo, esperado in [
        ("Texto renombrado como PNG", b"esto no es una imagen", "image/png", 422),
        ("PNG truncado", png[:len(png) // 2], "image/png", 422),
        ("Documento PDF", b"%PDF-1.4", "application/pdf", 415),
        ("Archivo de 6 MB", b"0" * 6 * 2**20, "image/png", 413)]:
    e, r, ms = enviar(datos, tipo)
    fallos += e != esperado
    fila = {"caso": caso, "esperado": esperado, "estado": e, "respuesta_ms": ms, **r["error"]}
    informe["invalidas"].append(fila)
    print(fila)
informe["disponible_tras_errores"] = esperar_salud(2)[0] == 200
SALIDA.write_text(json.dumps(informe, indent=2, ensure_ascii=False) + "\n", "utf-8")
print("Fallos:", fallos)
sys.exit(bool(fallos))
