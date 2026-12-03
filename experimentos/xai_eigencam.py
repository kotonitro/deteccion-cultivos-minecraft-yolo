"""XAI: mapas de activación EigenCAM para ver en qué zonas de la imagen se fija el modelo.

EigenCAM (Muhammad y Yeasin, 2020) no necesita gradientes ni una clase objetivo: toma las activaciones
de una capa, calcula su primera componente principal (SVD) y la proyecta como mapa de calor. Aquí se
usa sobre las 3 salidas del cuello de YOLOv8 que alimentan la cabeza de detección (capas 15, 18 y 21:
escalas P3/8, P4/16 y P5/32), y los 3 mapas se promedian.

El mapa se superpone a la imagen (cv2.applyColorMap) y encima se dibujan las detecciones con OpenCV.
Rojo = zona que más activa al modelo; azul = zona ignorada.

Uso:
    python experimentos/xai_eigencam.py [fuentes ...] [--conf 0.25]
Salida: experimentos/resultados_xai/*_eigencam.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from comun import DISPOSITIVO, IMG_EXT, MODELO, RAIZ, dibujar
from ultralytics import YOLO

CAPAS = (15, 18, 21)


def proyeccion_eigen(act):
    """act: (C, H, W) -> mapa (H, W) con la 1.ª componente principal, normalizado a [0, 1]."""
    c, h, w = act.shape
    x = act.reshape(c, -1).T                      # (HW, C)
    x = x - x.mean(0, keepdims=True)
    _, _, vt = torch.linalg.svd(x, full_matrices=False)
    m = (x @ vt[0]).reshape(h, w)
    if m.max() < -m.min():                        # el signo de la SVD es arbitrario
        m = -m
    m = m.clamp(min=0)
    return (m / (m.max() + 1e-9)).cpu().numpy()


def eigencam(red, img_bgr):
    """Mapa EigenCAM (tamaño de la imagen original) promediando las capas CAPAS."""
    h0, w0 = img_bgr.shape[:2]
    s = 640 / max(h0, w0)
    w, h = (round(w0 * s / 32) * 32, round(h0 * s / 32) * 32)  # múltiplos de 32 (stride máximo)
    x = cv2.resize(img_bgr, (w, h))[..., ::-1].transpose(2, 0, 1)
    x = torch.from_numpy(np.ascontiguousarray(x)).float().div(255).unsqueeze(0).to(DISPOSITIVO)

    acts = {}
    hooks = [red.model[i].register_forward_hook(lambda _m, _i, o, i=i: acts.__setitem__(i, o.detach()))
             for i in CAPAS]
    with torch.no_grad():
        red(x)
    for hk in hooks:
        hk.remove()

    mapa = np.mean([cv2.resize(proyeccion_eigen(acts[i][0].float()), (w0, h0)) for i in CAPAS], axis=0)
    return mapa / (mapa.max() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fuentes", nargs="*", type=Path)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    fuentes = a.fuentes or [RAIZ / "datos_prueba"]
    imgs = []
    for f in fuentes:
        imgs += sorted(x for x in f.iterdir() if x.suffix.lower() in IMG_EXT) if f.is_dir() else [f]
    salida = RAIZ / "experimentos" / "resultados_xai"
    salida.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(str(MODELO))
    red = yolo.model.to(DISPOSITIVO).float().eval()
    for p in imgs:
        img = cv2.imread(str(p))
        mapa = eigencam(red, img)
        calor = cv2.applyColorMap((mapa * 255).astype(np.uint8), cv2.COLORMAP_JET)
        vis = cv2.addWeighted(img, 0.5, calor, 0.5, 0)
        res = yolo.predict(img, conf=a.conf, verbose=False)[0]
        dets = dibujar(vis, res, yolo.names)
        cv2.imwrite(str(salida / f"{p.stem}_eigencam.jpg"), vis)
        print(f"{p.name}: {len(dets)} detecciones, activación media {mapa.mean():.2f}")


if __name__ == "__main__":
    main()
