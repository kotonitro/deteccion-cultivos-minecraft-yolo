"""Compara la inferencia estándar contra SAHI sobre el split de TEST del dataset (con etiquetas reales).

Uso:
    python experimentos/evaluar_sahi.py [--dataset ../dataset] [--cortes 320 480]

Métricas:
  * P, R, F1, TP/FP/FN a conf=0.25 e IoU>=0.5 con la MISMA clase (mismo criterio que el Avance 3:
    emparejamiento greedy por confianza descendente).
  * mAP50 y mAP50-95 con conf=0.01, calculados con `ap_per_class` de Ultralytics.
Salida: experimentos/resultados_eval_sahi.csv
"""
import argparse
import csv
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from comun import IMG_EXT, MODELO, RAIZ, DISPOSITIVO, cargar_sahi, predecir_sahi
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

logging.getLogger("sahi").setLevel(logging.ERROR)  # avisos de cambio de NMS a conf baja
IOUS = np.linspace(0.5, 0.95, 10)


def iou_matriz(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def cargar_gt(txt, w, h):
    filas = [list(map(float, l.split())) for l in txt.read_text().splitlines() if l.strip()] if txt.exists() else []
    f = np.array(filas).reshape(-1, 5)
    c, xc, yc, bw, bh = f.T
    return c.astype(int), np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)


def emparejar(p_box, p_conf, p_cls, g_box, g_cls, iou_thr):
    """Greedy por confianza: devuelve un booleano TP por predicción."""
    ious = iou_matriz(p_box, g_box)
    usado = np.zeros(len(g_cls), bool)
    tp = np.zeros(len(p_cls), bool)
    for i in np.argsort(-p_conf):
        cand = np.where((g_cls == p_cls[i]) & ~usado & (ious[i] >= iou_thr))[0] if len(g_cls) else []
        if len(cand):
            usado[cand[np.argmax(ious[i, cand])]] = True
            tp[i] = True
    return tp


def evaluar(nombre, predecir, imagenes, etiquetas, nc, predecir_025=None):
    """predecir: conf>=0.01 (para mAP). predecir_025: conf>=0.25 (para P/R); por defecto filtra predecir."""
    tp_m, conf_m, cls_m, gt_m = [], [], [], []
    TP = FP = FN = 0
    t0 = time.perf_counter()
    for img_p in imagenes:
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        g_cls, g_box = cargar_gt(etiquetas / f"{img_p.stem}.txt", w, h)
        p_box, p_conf, p_cls = predecir(img)
        gt_m.append(g_cls)
        # mAP: todas las predicciones (conf >= 0.01), TP para cada umbral IoU
        tp_m.append(np.stack([emparejar(p_box, p_conf, p_cls, g_box, g_cls, t) for t in IOUS], 1)
                    if len(p_cls) else np.zeros((0, 10), bool))
        conf_m.append(p_conf)
        cls_m.append(p_cls)
        # conteos a conf 0.25
        if predecir_025 is None:
            k = p_conf >= 0.25
            b, c, l = p_box[k], p_conf[k], p_cls[k]
        else:
            b, c, l = predecir_025(img)
        tp = emparejar(b, c, l, g_box, g_cls, 0.5)
        TP += tp.sum()
        FP += (~tp).sum()
        FN += len(g_cls) - tp.sum()
    seg = (time.perf_counter() - t0) / len(imagenes)
    r = ap_per_class(np.concatenate(tp_m), np.concatenate(conf_m), np.concatenate(cls_m), np.concatenate(gt_m))
    ap = r[5]  # (nc_presentes, 10)
    P, R = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    fila = {"metodo": nombre, "P@0.25": P, "R@0.25": R, "F1@0.25": 2 * P * R / max(P + R, 1e-9),
            "TP": int(TP), "FP": int(FP), "FN": int(FN),
            "mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean(), "s/imagen": seg}
    print(f"{nombre:<22} P={fila['P@0.25']:.3f} R={fila['R@0.25']:.3f} F1={fila['F1@0.25']:.3f} "
          f"TP={TP} FP={FP} FN={FN} mAP50={fila['mAP50']:.3f} mAP50-95={fila['mAP50-95']:.3f} ({seg:.2f} s/img)")
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=RAIZ.parent / "dataset", type=Path)
    ap.add_argument("--cortes", nargs="+", type=int, default=[320, 480])
    a = ap.parse_args()
    imgs = sorted(p for p in (a.dataset / "test" / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    lbls = a.dataset / "test" / "labels"

    yolo = YOLO(str(MODELO))
    nc = len(yolo.names)
    print(f"{len(imgs)} imágenes de test | dispositivo {DISPOSITIVO}\n")

    def estandar(img):
        b = yolo.predict(img, conf=0.01, imgsz=640, verbose=False, device=DISPOSITIVO)[0].boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)

    filas = [evaluar("estandar (640)", estandar, imgs, lbls, nc)]
    sahi, sahi_025 = cargar_sahi(conf=0.01), cargar_sahi(conf=0.25)
    for c in a.cortes:
        filas.append(evaluar(f"SAHI corte {c}", lambda img, c=c: predecir_sahi(sahi, img, c), imgs, lbls, nc,
                             predecir_025=lambda img, c=c: predecir_sahi(sahi_025, img, c)))
        filas.append(evaluar(f"SAHI corte {c} agnóst.", lambda img, c=c: predecir_sahi(sahi, img, c, agnostico=True),
                             imgs, lbls, nc,
                             predecir_025=lambda img, c=c: predecir_sahi(sahi_025, img, c, agnostico=True)))

    out = RAIZ / "experimentos" / "resultados_eval_sahi.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        for f in filas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in f.items()})
    print(f"\nGuardado en {out.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
