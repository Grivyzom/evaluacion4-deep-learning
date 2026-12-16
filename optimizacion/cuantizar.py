"""Cuantización INT8 con ONNX Runtime: dinámica y estática (QDQ).

La calibración estática usa 1.000 imágenes de ENTRENAMIENTO (100 por clase).

Los pesos usan 7 bits (reduce_range). En CPU x86 sin instrucciones VNNI, ONNX
Runtime suma productos uint8 x int8 en 16 bits y el resultado puede saturarse. Con
8 bits la accuracy en prueba cayó de 0,9130 a 0,8946 en el equipo Windows del CI.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .datos import SEED, cargar_train_val

DIR = Path(__file__).resolve().parents[1] / "models"


class Lector(CalibrationDataReader):
    def __init__(self, x):
        self.lotes = iter([{"imagen": x[i:i + 50].astype(np.float32)}
                           for i in range(0, len(x), 50)])

    def get_next(self):
        return next(self.lotes, None)


def muestras_calibracion(por_clase: int = 100) -> np.ndarray:
    x, _, y, _ = cargar_train_val()
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], por_clase, replace=False)
                          for c in range(10)])
    return x[rng.permutation(idx)]


def estatica(origen: Path, destino: Path) -> Path:
    previo = destino.with_suffix(".pre.onnx")
    quant_pre_process(str(origen), str(previo))
    quantize_static(str(previo), str(destino), Lector(muestras_calibracion()),
                    quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    previo.unlink()
    return destino


def dinamica(origen: Path, destino: Path) -> Path:
    previo = destino.with_suffix(".pre.onnx")
    quant_pre_process(str(origen), str(previo))
    quantize_dynamic(str(previo), str(destino), per_channel=True, reduce_range=True, weight_type=QuantType.QUInt8)
    previo.unlink()
    return destino


if __name__ == "__main__":
    print(dinamica(DIR / "cnn_fp32.onnx", DIR / "cnn_int8_dinamico.onnx"))
    print(estatica(DIR / "cnn_fp32.onnx", DIR / "cnn_int8_estatico.onnx"))
    print(estatica(DIR / "cnn_poda_magnitud.onnx", DIR / "cnn_poda_magnitud_int8.onnx"))
    print(estatica(DIR / "cnn_poda_estructurada.onnx", DIR / "cnn_poda_estructurada_int8.onnx"))
    print(estatica(DIR / "cnn_poda_alineada.onnx", DIR / "cnn_poda_alineada_int8.onnx"))
