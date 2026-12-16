"""Carga de Fashion-MNIST y particiones idénticas a las de la Evaluación 3.

No depende de TensorFlow: lee directamente los archivos IDX oficiales de
Zalando Research y verifica su MD5 contra los publicados en el README oficial.
"""
from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
SEED = 42
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
ARCHIVOS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def _ruta(nombre: str) -> Path:
    DIR_DATOS.mkdir(exist_ok=True)
    destino = DIR_DATOS / nombre
    if not destino.exists():
        urllib.request.urlretrieve(URL + nombre, destino)
    md5 = hashlib.md5(destino.read_bytes()).hexdigest()
    if md5 != ARCHIVOS[nombre]:
        raise ValueError(f"MD5 inesperado en {nombre}: {md5}")
    return destino


def _imagenes(nombre: str) -> np.ndarray:
    with gzip.open(_ruta(nombre)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28, 1)


def _etiquetas(nombre: str) -> np.ndarray:
    with gzip.open(_ruta(nombre)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)


def cargar_train_val():
    """48.000 train / 12.000 val, estratificado, misma semilla que la Ev. 3."""
    x = _imagenes("train-images-idx3-ubyte.gz")
    y = _etiquetas("train-labels-idx1-ubyte.gz")
    return train_test_split(x, y, test_size=0.20, stratify=y, random_state=SEED)


def cargar_test():
    """10.000 imágenes reservadas. Solo para la medición final."""
    return _imagenes("t10k-images-idx3-ubyte.gz"), _etiquetas("t10k-labels-idx1-ubyte.gz")
