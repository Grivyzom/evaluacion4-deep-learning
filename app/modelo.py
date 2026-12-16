"""Carga del artefacto versionado y ejecución de inferencias con ONNX Runtime."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import onnxruntime as ort

from . import config
from .clases import CLASES_ES


class Clasificador:
    def __init__(self, version: str = ""):
        registro = json.loads((config.DIR_MODELOS / "registro.json").read_text("utf-8"))
        self.version = version or registro["activa"]
        if self.version not in registro["versiones"]:
            raise RuntimeError(f"Versión de modelo desconocida: {self.version}")
        info = registro["versiones"][self.version]
        ruta = config.DIR_MODELOS / info["archivo"]
        contenido = ruta.read_bytes()
        if hashlib.sha256(contenido).hexdigest() != info["sha256"]:
            raise RuntimeError(f"El SHA-256 de {ruta.name} no coincide con el registro.")
        self.variante, self.archivo = info["variante"], ruta.name

        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = config.HILOS
        opciones.inter_op_num_threads = 1
        self.sesion = ort.InferenceSession(contenido, opciones,
                                           providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        # Calentamiento y autoprueba: si falla, el servicio no arranca.
        self.predecir(np.zeros((1, 28, 28, 1), np.float32))

    def predecir(self, tensor: np.ndarray) -> np.ndarray:
        prob = self.sesion.run(None, {self.entrada: tensor})[0]
        if prob.shape != (len(tensor), len(CLASES_ES)) or not np.isfinite(prob).all():
            raise RuntimeError("Salida inesperada del modelo.")
        return prob
