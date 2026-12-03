"""Funciones compartidas por los experimentos (SAHI y XAI)."""
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from inference import color_de, dibujar  # noqa: E402,F401  (dibujo con OpenCV del pipeline principal)

if torch.version.hip is not None:  # mismo workaround que inference.py (MIOpen roto en ROCm/Windows)
    torch.backends.cudnn.enabled = False

DISPOSITIVO = "cuda:0" if torch.cuda.is_available() else "cpu"
MODELO = RAIZ / "best.pt"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def cargar_sahi(conf):
    """Modelo envuelto para SAHI."""
    from sahi import AutoDetectionModel

    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(MODELO),
                                              confidence_threshold=conf, device=DISPOSITIVO)


def predecir_sahi(modelo_sahi, imagen_bgr, tam_corte, solape=0.2, umbral_fusion=0.5, agnostico=False):
    """Inferencia por cortes (SAHI) + predicción de la imagen completa, fusionadas.

    Devuelve (cajas xyxy [N,4], confianzas [N], clases [N]) como arrays de numpy.
    """
    from sahi.predict import get_sliced_prediction

    rgb = np.ascontiguousarray(imagen_bgr[..., ::-1])
    res = get_sliced_prediction(
        rgb, modelo_sahi,
        slice_height=tam_corte, slice_width=tam_corte,
        overlap_height_ratio=solape, overlap_width_ratio=solape,
        perform_standard_pred=True,            # también predice la imagen entera (objetos grandes)
        postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
        postprocess_match_threshold=umbral_fusion, postprocess_class_agnostic=agnostico,  # True: fusiona cajas solapadas aunque sean de clases distintas
        verbose=0,
    )
    preds = res.object_prediction_list
    cajas = np.array([p.bbox.to_xyxy() for p in preds], dtype=float).reshape(-1, 4)
    confs = np.array([p.score.value for p in preds], dtype=float)
    clases = np.array([p.category.id for p in preds], dtype=int)
    return cajas, confs, clases


class ResultadoSimple:
    """Imita la interfaz de `results.boxes` de Ultralytics para reutilizar `dibujar()`."""

    class _Cajas:
        def __init__(self, xyxy, conf, cls):
            self.xyxy, self.conf, self.cls = torch.tensor(xyxy), torch.tensor(conf), torch.tensor(cls)

    def __init__(self, xyxy, conf, cls):
        self.boxes = self._Cajas(xyxy, conf, cls)
