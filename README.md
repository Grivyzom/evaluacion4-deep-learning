# Clasificador de prendas: despliegue de un modelo Deep Learning

Evaluación 4 de Machine Learning, INACAP Valdivia, sección TIEL26. Autor: Francisco Fuentealba.

Servicio que recibe una imagen y devuelve la clase de la prenda con su confianza. Usa la CNN propia de la Evaluación 3 (Fashion-MNIST, 10 clases), podada al 50 %, cuantizada a INT8 y ejecutada con ONNX Runtime. No reentrena ni necesita TensorFlow.

| | Keras original | Producción (v1.1.1) |
|---|---|---|
| Tamaño | 3,61 MB | 0,33 MB |
| Latencia media / p95 | 1,40 / 1,97 ms | 0,20 / 0,30 ms |
| RAM del proceso | 566 MB | 64 MB |
| Accuracy / F1 macro en prueba | 0,9101 / 0,9096 | 0,9130 / 0,9123 |

Medido con 1 hilo y 1.000 inferencias por variante. Tabla completa, hardware y versiones en `resultados/benchmark.json`.

## Arranque

Requiere Python 3.12 o 3.13. La primera vez instala las dependencias.

- **Windows:** doble clic en `iniciar.bat`
- **Linux o macOS:** `./iniciar.sh`
- **Docker:** `docker build -t clasificador-prendas .` y luego `docker run -p 8000:8000 clasificador-prendas`

Después abra <http://127.0.0.1:8000>. La documentación interactiva de la API está en `/docs`. El servicio solo escucha en el propio equipo, salvo con Docker.

## Solicitud y respuesta

```bash
curl -F "archivo=@tests/muestras/clase_9.png;type=image/png" http://127.0.0.1:8000/predecir
```

En PowerShell use `curl.exe` en lugar de `curl`.

```json
{
  "clase": "Botín",
  "confianza": 0.9961,
  "requiere_revision": false,
  "top3": [{"clase": "Botín", "confianza": 0.9961}, {"clase": "Bolso", "confianza": 0.0}, {"clase": "Zapatilla", "confianza": 0.0}],
  "modelo": "v1.1.1",
  "inferencia_ms": 0.829,
  "id_solicitud": "03a14c98e784"
}
```

`GET /salud` informa el estado y la versión cargada. Los errores tienen la forma `{"error": {"codigo", "mensaje"}, "id_solicitud"}`:

| Estado | Caso |
|---|---|
| 400 | Archivo vacío |
| 411 | Falta `Content-Length` |
| 413 | Más de 5 MB o de 25 millones de píxeles |
| 415 | Tipo distinto de PNG, JPEG o WEBP |
| 422 | Contenido ilegible, lado menor a 28 px, imagen uniforme o falta el campo `archivo` |

## Pruebas

```bash
python -m venv .venv                      # si aún no existe
# Windows: .venv\Scripts\activate         Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest                          # carga, inferencia, entradas inválidas y reversión
python scripts/verificar_calidad.py       # cada versión: accuracy y F1 macro >= 0,90
python scripts/probar_servicio.py         # con el servicio ya iniciado: 10 válidas y 4 inválidas
```

GitHub Actions ejecuta todo lo anterior en Linux y Windows ante cada `push` o `pull request`, y además construye y prueba la imagen Docker (`.github/workflows/ci.yml`).

## Modelos

Están en `models/`. `registro.json` indica la versión activa, el archivo y su SHA-256, que el servicio verifica al arrancar.

| Archivo | Contenido |
|---|---|
| `cnn_propia_original.keras` | Modelo de la Evaluación 3, sin cambios |
| `cnn_fp32.onnx` | **v1.0.0**, exportación directa. Versión estable para reversión |
| `cnn_poda_magnitud_int8.onnx` | **v1.1.1**, versión de producción. Reemplaza a v1.1.0, que perdía calidad en CPU sin instrucciones VNNI |
| Resto | Variantes evaluadas en el benchmark |

**Actualizar:** agregar el archivo y su entrada en `registro.json`, abrir un pull request y esperar el CI. Luego activar la versión y reiniciar.
**Revertir:** `python scripts/activar_version.py v1.0.0` y reiniciar el servicio.

## Reproducir la optimización

```bash
pip install -r requirements-optimizacion.txt
python -m optimizacion.exportar_onnx      # Keras -> ONNX
python -m optimizacion.podar              # unos 15 min en 2 núcleos
python -m optimizacion.cuantizar          # INT8, calibrada con entrenamiento
python -m optimizacion.medir              # benchmark
python -m optimizacion.consistencia       # ONNX frente a Keras
python -m optimizacion.seleccionar        # aplica la regla de selección
python -m optimizacion.evaluar_servicio   # umbral de revisión y fotos simuladas
python -m optimizacion.analizar           # F1 por clase y prueba de McNemar
```

El dataset se descarga solo y se verifica por MD5. Para medir en otro equipo sin TensorFlow: `python -m optimizacion.medir --solo-onnx --salida resultados/benchmark_mi_equipo.json`. Volver a podar cambia los archivos `.onnx`; en ese caso hay que actualizar el SHA-256 en `registro.json`.

## Estructura

```text
app/            servicio: API, preprocesamiento, carga del modelo y página web
optimizacion/   exportación, cuantización, poda, benchmark y selección
models/         artefactos y registro de versiones
scripts/        prueba del servicio, control de calidad y cambio de versión
tests/          pruebas automáticas y 10 imágenes de muestra
resultados/     métricas y evidencias en JSON
```

Configuración opcional por variables de entorno en `.env.example`. El servicio no usa claves ni guarda imágenes: registra hora, estado, tiempo, clase y código de error.

## Limitaciones

- Solo reconoce las 10 clases de Fashion-MNIST y siempre responde una de ellas, aunque la imagen no sea una prenda.
- Espera una sola prenda, centrada y sobre fondo liso. No se evaluó con fotografías reales, solo con imágenes del dataset transformadas para parecerlo.
- *Camisa* es la clase más débil. Con confianza menor a 0,60 se marca `requiere_revision`.
- Es una sola instancia sin autenticación ni HTTPS. Para exponerla a una red hace falta un proxy que los agregue.

## Créditos

Fashion-MNIST: Xiao, Rasul y Vollgraf (2017), Zalando Research, licencia MIT. Bibliotecas: ONNX Runtime, ONNX, tf2onnx, TensorFlow/Keras, FastAPI, Uvicorn, Pillow, NumPy, scikit-learn y pytest. Código y documentación desarrollados con asistencia de Claude (Anthropic).
