"""Exporta modelos Keras a ONNX. Requiere requirements-optimizacion.txt."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

OPSET = 17
DIR = Path(__file__).resolve().parents[1] / "models"


def exportar(modelo, destino: Path) -> Path:
    import onnx
    import tensorflow as tf
    import tf2onnx

    # Grafo de inferencia: Dropout inactivo y BatchNormalization con medias fijas.
    firma = [tf.TensorSpec((None, 28, 28, 1), tf.float32, name="imagen")]
    funcion = tf.function(lambda imagen: modelo(imagen, training=False), input_signature=firma)
    grafo, _ = tf2onnx.convert.from_function(funcion, input_signature=firma, opset=OPSET)
    onnx.checker.check_model(grafo)
    onnx.save(grafo, destino)
    return destino


if __name__ == "__main__":
    import keras

    m = keras.models.load_model(DIR / "cnn_propia_original.keras")
    print(exportar(m, DIR / "cnn_fp32.onnx"))
