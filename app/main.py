"""API de inferencia y página web. Arranque: uvicorn app.main:app"""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from . import config
from .clases import CLASES_ES
from .modelo import Clasificador
from .preprocesamiento import ErrorImagen, a_tensor, validar_y_abrir

VERSION_SERVICIO = "1.0.0"
log = logging.getLogger("clasificador")
log.setLevel(logging.INFO)
if not log.handlers:
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.propagate = False


def registrar(evento: str, **campos) -> None:
    """Una línea JSON por evento. Nunca incluye la imagen ni el nombre del archivo."""
    hora = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log.info(json.dumps({"hora": hora, "evento": evento, **campos}, ensure_ascii=False))


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    app.state.modelo = Clasificador(config.VERSION_MODELO)
    registrar("inicio", servicio=VERSION_SERVICIO, modelo=app.state.modelo.version,
              variante=app.state.modelo.variante)
    yield
    registrar("detencion")


app = FastAPI(title="Clasificador de prendas", version=VERSION_SERVICIO, lifespan=ciclo_de_vida)


def respuesta_error(request: Request, estado: int, codigo: str, mensaje: str) -> JSONResponse:
    request.state.codigo_error = codigo
    return JSONResponse({"error": {"codigo": codigo, "mensaje": mensaje},
                         "id_solicitud": request.state.id}, estado)


@app.middleware("http")
async def trazar(request: Request, call_next):
    request.state.id = uuid.uuid4().hex[:12]
    inicio = time.perf_counter()
    largo = request.headers.get("content-length", "")
    if request.method == "POST" and not largo.isdigit():
        respuesta = respuesta_error(request, 411, "falta_content_length",
                                    "La solicitud debe indicar Content-Length.")
    # Margen de 64 KB para las cabeceras multipart.
    elif largo.isdigit() and int(largo) > config.MAX_BYTES + 65536:
        # Se descarta el cuerpo sin guardarlo: si se respondiera antes de leerlo, el
        # cliente vería una conexión cortada en lugar del error 413.
        if int(largo) <= 20 * config.MAX_BYTES:
            async for _ in request.stream():
                pass
        respuesta = respuesta_error(request, 413, "archivo_muy_grande",
                                    f"El archivo supera {config.MAX_BYTES // 1024} KB.")
    else:
        try:
            respuesta = await call_next(request)
        except Exception as e:  # último recurso: no exponer detalles internos
            registrar("excepcion", id=request.state.id, tipo=type(e).__name__)
            respuesta = respuesta_error(request, 500, "error_interno",
                                        "Error interno del servicio.")
    ms = round((time.perf_counter() - inicio) * 1000, 2)
    respuesta.headers["X-Id-Solicitud"] = request.state.id
    respuesta.headers["X-Tiempo-Ms"] = str(ms)
    registrar("solicitud", id=request.state.id, metodo=request.method, ruta=request.url.path,
              estado=respuesta.status_code, ms=ms,
              error=getattr(request.state, "codigo_error", None),
              clase=getattr(request.state, "clase", None))
    return respuesta


@app.exception_handler(ErrorImagen)
async def manejar_error_imagen(request: Request, e: ErrorImagen):
    return respuesta_error(request, e.estado, e.codigo, e.mensaje)


@app.exception_handler(RequestValidationError)
async def manejar_solicitud_invalida(request: Request, e: RequestValidationError):
    return respuesta_error(request, 422, "solicitud_invalida",
                           "Envíe la imagen como multipart/form-data en el campo 'archivo'.")


@app.get("/", include_in_schema=False)
def pagina():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/salud")
def salud(request: Request):
    m = request.app.state.modelo
    return {"estado": "ok", "servicio": VERSION_SERVICIO, "modelo": m.version,
            "variante": m.variante, "archivo": m.archivo}


def _inferir(modelo: Clasificador, datos: bytes, tipo: str | None):
    tensor = a_tensor(validar_y_abrir(datos, tipo))
    inicio = time.perf_counter()
    prob = modelo.predecir(tensor)[0]
    return prob, (time.perf_counter() - inicio) * 1000


@app.post("/predecir")
async def predecir(request: Request, archivo: UploadFile = File(...)):
    modelo = request.app.state.modelo
    datos = await archivo.read(config.MAX_BYTES + 1)
    prob, ms = await run_in_threadpool(_inferir, modelo, datos, archivo.content_type)
    orden = prob.argsort()[::-1][:3]
    request.state.clase = CLASES_ES[orden[0]]
    return {
        "clase": CLASES_ES[orden[0]],
        "confianza": round(float(prob[orden[0]]), 4),
        "requiere_revision": bool(prob[orden[0]] < config.UMBRAL_REVISION),
        "top3": [{"clase": CLASES_ES[i], "confianza": round(float(prob[i]), 4)} for i in orden],
        "modelo": modelo.version,
        "inferencia_ms": round(ms, 3),
        "id_solicitud": request.state.id,
    }
