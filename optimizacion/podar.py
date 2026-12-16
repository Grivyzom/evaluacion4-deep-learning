"""Poda de la CNN propia. Parte siempre de los pesos de la Evaluación 3.

1. Magnitud: anula el 50 % de los pesos convolucionales y densos más pequeños
   (umbral global) y ajusta 3 épocas manteniendo los ceros.
2. Estructurada: elimina los filtros de menor norma L1, reconstruye una red más
   angosta y la ajusta 6 épocas. Hay dos configuraciones:
   - "estructurada_30": 30 % uniforme (22/45/90 filtros).
   - "estructurada_alineada": 16/48/96 filtros. Se agregó al medir que la primera
     no reducía la latencia: ONNX Runtime vectoriza las convoluciones en bloques
     de 8 o 16 canales y 22/45/90 no son múltiplos.

Uso: python -m optimizacion.podar [estructurada_30|estructurada_alineada|magnitud_50 ...]

El ajuste usa solo entrenamiento, y validación para elegir la mejor época. El
conjunto de prueba no se carga en este módulo.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf
from keras import layers, regularizers

from .datos import SEED, cargar_train_val
from .exportar_onnx import exportar

RAIZ = Path(__file__).resolve().parents[1]
DIR = RAIZ / "models"
CONVS = ["conv1_a", "conv1_b", "conv2_a", "conv2_b", "conv3_a", "conv3_b"]
DISPERSION = 0.50
ESTRUCTURADAS = {  # filtros por bloque y nombre de archivo
    "estructurada_30": ((22, 45, 90), "cnn_poda_estructurada"),
    "estructurada_alineada": ((16, 48, 96), "cnn_poda_alineada"),
}
EPOCAS_MAGNITUD, EPOCAS_ESTRUCTURADA = 3, 6


def construir_cnn(filtros: dict[str, int]) -> keras.Model:
    """Misma topología de la Evaluación 3, con cantidad de filtros configurable."""
    l2 = regularizers.l2(1e-4)
    ent = keras.Input((28, 28, 1), name="entrada_gris_28x28")
    x = layers.Rescaling(1 / 255.0, name="normalizacion_0_1")(ent)
    for b, caida in ((1, 0.20), (2, 0.30), (3, 0.40)):
        for s in "ab":
            x = layers.Conv2D(filtros[f"conv{b}_{s}"], 3, padding="same", use_bias=False,
                              kernel_regularizer=l2, name=f"conv{b}_{s}")(x)
            x = layers.BatchNormalization(name=f"bn{b}_{s}")(x)
            x = layers.Activation("relu", name=f"relu{b}_{s}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{b}")(x)
        x = layers.Dropout(caida, name=f"drop{b}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="dense_128")(x)
    x = layers.Dropout(0.40, name="drop_fc")(x)
    return keras.Model(ent, layers.Dense(10, activation="softmax", name="salida_10_clases")(x))


def podar_estructurada(origen: keras.Model, por_bloque: tuple[int, ...]) -> keras.Model:
    conservar = {}
    for n in CONVS:
        k = origen.get_layer(n).get_weights()[0]
        norma = np.abs(k).sum(axis=(0, 1, 2))
        cantidad = por_bloque[int(n[4]) - 1]
        conservar[n] = np.sort(np.argsort(norma)[::-1][:cantidad])
    nueva = construir_cnn({n: len(i) for n, i in conservar.items()})
    previos = np.array([0])
    for n in CONVS:
        idx = conservar[n]
        k = origen.get_layer(n).get_weights()[0]
        nueva.get_layer(n).set_weights([k[:, :, previos][:, :, :, idx]])
        bn = n.replace("conv", "bn")
        nueva.get_layer(bn).set_weights([w[idx] for w in origen.get_layer(bn).get_weights()])
        previos = idx
    k, b = origen.get_layer("dense_128").get_weights()
    nueva.get_layer("dense_128").set_weights([k[previos], b])
    nueva.get_layer("salida_10_clases").set_weights(
        origen.get_layer("salida_10_clases").get_weights())
    return nueva


class MantenerCeros(keras.callbacks.Callback):
    """Poda por magnitud con umbral global; reaplica la máscara tras cada lote."""

    def __init__(self, modelo):
        super().__init__()
        self.pesos = [modelo.get_layer(n).kernel for n in [*CONVS, "dense_128"]]
        valores = [np.abs(p.numpy()) for p in self.pesos]
        umbral = np.quantile(np.concatenate([v.ravel() for v in valores]), DISPERSION)
        self.mascaras = [tf.constant((v > umbral).astype("float32")) for v in valores]
        self.aplicar()

    def aplicar(self):
        for p, m in zip(self.pesos, self.mascaras):
            p.assign(p * m)

    def on_train_batch_end(self, batch, logs=None):
        self.aplicar()

    def dispersion(self) -> float:
        ceros = sum(int((p.numpy() == 0).sum()) for p in self.pesos)
        return ceros / sum(int(np.prod(p.shape)) for p in self.pesos)


class MejorEpoca(keras.callbacks.Callback):
    """Conserva los pesos con mayor accuracy de validación."""

    mejor, pesos = -1.0, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_accuracy"] > self.mejor:
            self.mejor, self.pesos = logs["val_accuracy"], self.model.get_weights()

    def on_train_end(self, logs=None):
        self.model.set_weights(self.pesos)


def ajustar(modelo, epocas, lr, extra=()):
    xt, xv, yt, yv = cargar_train_val()
    aumento = keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.05, fill_mode="constant", seed=SEED),
        layers.RandomTranslation(0.08, 0.08, fill_mode="constant", seed=SEED),
        layers.RandomZoom(0.08, fill_mode="constant", seed=SEED),
    ])
    ds = (tf.data.Dataset.from_tensor_slices((xt, yt)).shuffle(12000, seed=SEED).batch(128)
          .map(lambda x, y: (aumento(tf.cast(x, tf.float32), training=True), y),
               num_parallel_calls=2).prefetch(4))
    pasos = epocas * int(np.ceil(len(xt) / 128))
    modelo.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, pasos)),
                   "sparse_categorical_crossentropy", metrics=["accuracy"])
    antes = modelo.evaluate(xv.astype("float32"), yv, batch_size=256, verbose=0)[1]
    t = time.perf_counter()
    h = modelo.fit(ds, validation_data=(xv.astype("float32"), yv), epochs=epocas, verbose=2,
                   callbacks=[*extra, MejorEpoca()])
    return {"val_accuracy_antes_de_ajuste": round(float(antes), 4),
            "val_accuracy_por_epoca": [round(float(v), 4) for v in h.history["val_accuracy"]],
            "segundos": round(time.perf_counter() - t, 1), "epocas": epocas, "lr_inicial": lr}


def main(pedidas: list[str]):
    ruta = RAIZ / "resultados" / "poda.json"
    registro = json.loads(ruta.read_text("utf-8")) if ruta.exists() else {}
    for nombre in pedidas or [*ESTRUCTURADAS, "magnitud_50"]:
        keras.utils.set_random_seed(SEED)
        original = keras.models.load_model(DIR / "cnn_propia_original.keras")
        if nombre == "magnitud_50":
            modelo, archivo = original, "cnn_poda_magnitud"
            mascara = MantenerCeros(modelo)
            info = ajustar(modelo, EPOCAS_MAGNITUD, 2e-4, [mascara])
            info["dispersion_lograda"] = round(mascara.dispersion(), 4)
        else:
            filtros, archivo = ESTRUCTURADAS[nombre]
            modelo = podar_estructurada(original, filtros)
            info = ajustar(modelo, EPOCAS_ESTRUCTURADA, 5e-4)
            info |= {"filtros": {n: modelo.get_layer(n).filters for n in CONVS},
                     "parametros_antes": original.count_params(),
                     "parametros_despues": modelo.count_params()}
        registro[nombre] = info
        modelo.save(DIR / f"{archivo}.keras", include_optimizer=False)
        exportar(modelo, DIR / f"{archivo}.onnx")
        ruta.write_text(json.dumps(registro, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
