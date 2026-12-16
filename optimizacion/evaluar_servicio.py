"""Con VALIDACIÓN: cobertura del umbral de revisión y efecto del preprocesamiento de fotos."""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app import config
from app.modelo import Clasificador
from app.preprocesamiento import a_tensor, validar_y_abrir

from .datos import SEED, cargar_train_val

if __name__ == "__main__":
    _, x, _, y = cargar_train_val()
    m = Clasificador()
    p = np.concatenate([m.predecir(x[i:i + 200].astype(np.float32))
                        for i in range(0, len(x), 200)])
    ok, conf = p.argmax(1) == y, p.max(1)
    rev = conf < config.UMBRAL_REVISION

    # Foto simulada: ampliada a 300 px, fondo blanco, margen de 60 px, RGB y JPEG.
    idx = np.random.default_rng(SEED).choice(len(x), 2000, replace=False)
    aciertos = rechazos = 0
    for i in idx:
        g = Image.fromarray(x[i, :, :, 0]).resize((300, 300), Image.Resampling.BICUBIC)
        b = io.BytesIO()
        ImageOps.expand(ImageOps.invert(g).convert("RGB"), 60, "white").save(b, "JPEG", quality=90)
        try:
            t = a_tensor(validar_y_abrir(b.getvalue(), "image/jpeg"))
        except Exception:
            rechazos += 1
            continue
        aciertos += int(m.predecir(t)[0].argmax() == y[i])
    r = {"umbral": config.UMBRAL_REVISION,
         "derivadas_a_revision": round(float(rev.mean()), 4),
         "accuracy_automaticas": round(float(ok[~rev].mean()), 4),
         "accuracy_derivadas": round(float(ok[rev].mean()), 4),
         "errores_capturados": round(float((~ok & rev).sum() / (~ok).sum()), 4),
         "foto_simulada": {"n": len(idx), "accuracy_28x28_directo": float(ok[idx].mean()),
                           "accuracy_foto_simulada": aciertos / len(idx), "rechazos": rechazos}}
    (Path(__file__).resolve().parents[1] / "resultados" / "evaluacion_servicio.json").write_text(
        json.dumps(r, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(r, indent=2))
