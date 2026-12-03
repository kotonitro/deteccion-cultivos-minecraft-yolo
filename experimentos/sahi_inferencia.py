"""SAHI (Slicing Aided Hyper Inference) sobre las imágenes nuevas de alta resolución (datos_prueba/).

La imagen de 2560x1440 se corta en ventanas de `--corte` px con solape; cada ventana se predice a 640 px
(los cultivos lejanos se ven ~4 veces más grandes que en la inferencia normal) y las cajas se fusionan
con las de la predicción de la imagen completa. El dibujo se hace con OpenCV (`dibujar` de inference.py).

Uso:
    python experimentos/sahi_inferencia.py [--corte 640] [--conf 0.25] [--agnostico] [fuentes ...]
Salida: experimentos/resultados_sahi/*_sahi.jpg y detecciones_sahi.csv
"""
import argparse
import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from comun import IMG_EXT, RAIZ, ResultadoSimple, cargar_sahi, dibujar, predecir_sahi
from ultralytics import YOLO

logging.getLogger("sahi").setLevel(logging.ERROR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fuentes", nargs="*", type=Path)
    ap.add_argument("--corte", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--agnostico", action="store_true", help="fusionar cajas solapadas aunque sean de clases distintas")
    a = ap.parse_args()

    fuentes = a.fuentes or [RAIZ / "datos_prueba"]
    imgs = []
    for f in fuentes:
        imgs += sorted(x for x in f.iterdir() if x.suffix.lower() in IMG_EXT) if f.is_dir() else [f]
    salida = RAIZ / "experimentos" / "resultados_sahi"
    salida.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(str(RAIZ / "best.pt"))
    nombres = yolo.names
    sahi = cargar_sahi(a.conf)
    filas = []
    print(f"{'imagen':<26}{'estándar':>9}{'SAHI':>6}")
    for p in imgs:
        img = cv2.imread(str(p))
        n_std = len(yolo.predict(img, conf=a.conf, verbose=False)[0].boxes)
        cajas, confs, clases = predecir_sahi(sahi, img, a.corte, agnostico=a.agnostico)
        dets = dibujar(img, ResultadoSimple(cajas, confs, clases), nombres)
        cv2.imwrite(str(salida / f"{p.stem}_sahi.jpg"), img)
        print(f"{p.name:<26}{n_std:>9}{len(dets):>6}")
        filas += [(p.name, *d) for d in dets]

    with (salida / "detecciones_sahi.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["archivo", "clase", "confianza", "x1", "y1", "x2", "y2"])
        for f in filas:
            w.writerow([f[0], f[1], f"{f[2]:.4f}", *f[3:]])


if __name__ == "__main__":
    main()
