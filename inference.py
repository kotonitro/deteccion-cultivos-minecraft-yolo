"""Pipeline de inferencia: detección de madurez de cultivos en Minecraft.

Carga el modelo YOLOv8s entrenado en el Avance 3 (best.pt) con Ultralytics, lo ejecuta
sobre imágenes y/o videos nuevos y dibuja las cajas, la clase y la confianza
usando solo OpenCV (no se usa el `plot()` de Ultralytics).

Uso:
    python inference.py                         # procesa todo lo que hay en datos_prueba/
    python inference.py ruta/a/imagen.png       # una imagen
    python inference.py ruta/a/video.mp4 --show # un video, mostrando la ventana (ESC para salir)
    python inference.py --conf 0.4              # cambiar el umbral de confianza

Los resultados anotados se guardan en resultados/ y la lista de detecciones en
resultados/detecciones.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}

# Color fijo (BGR) por cultivo; la etapa cambia el tono, así se reconoce el cultivo a simple vista.
COLORES = {
    "bayas":     {"inicial": (180, 130, 255), "crecimiento": (120, 60, 230), "listo": (60, 0, 200)},
    "papa":      {"inicial": (170, 220, 255), "crecimiento": (90, 180, 240), "listo": (20, 130, 210)},
    "trigo":     {"inicial": (150, 255, 200), "crecimiento": (60, 220, 230), "listo": (0, 200, 255)},
    "zanahoria": {"inicial": (255, 230, 150), "crecimiento": (240, 170, 60), "listo": (0, 110, 255)},
}

# En PyTorch ROCm para Windows, MIOpen falla al compilar BatchNorm (ver entrenamiento/entrenar.py).
# Solo se desactiva en GPUs AMD; en CPU o NVIDIA no se toca nada.
if torch.version.hip is not None:
    torch.backends.cudnn.enabled = False


def color_de(nombre):
    cultivo, _, etapa = nombre.partition("_")
    return COLORES.get(cultivo, {}).get(etapa, (255, 255, 255))


def dibujar(frame, resultado, nombres):
    """Dibuja cajas, clase y confianza con OpenCV. Devuelve la lista de detecciones."""
    h, w = frame.shape[:2]
    grosor = max(2, round(min(h, w) / 400))
    escala = max(0.5, min(h, w) / 1200)
    detecciones = []
    cajas = resultado.boxes
    # Se dibuja de menor a mayor confianza: si dos cajas se solapan, la más segura queda encima.
    orden = sorted(zip(cajas.xyxy.int().tolist(), cajas.conf.tolist(), cajas.cls.int().tolist()), key=lambda c: c[1])
    for (x1, y1, x2, y2), conf, cls in orden:
        nombre = nombres[cls]
        color = color_de(nombre)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)

        texto = f"{nombre} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
        ty = y1 - th - base - 4 if y1 - th - base - 4 > 0 else y2  # etiqueta arriba, o abajo si no cabe
        cv2.rectangle(frame, (x1, ty), (x1 + tw + 6, ty + th + base + 4), color, cv2.FILLED)
        cv2.putText(frame, texto, (x1 + 3, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor,
                    cv2.LINE_AA)
        detecciones.append((nombre, conf, x1, y1, x2, y2))

    resumen = f"{len(detecciones)} detecciones"
    cv2.putText(frame, resumen, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, escala * 1.2, (0, 0, 0), grosor * 3, cv2.LINE_AA)
    cv2.putText(frame, resumen, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, escala * 1.2, (255, 255, 255), grosor, cv2.LINE_AA)
    return detecciones


def procesar_imagen(modelo, ruta, salida, conf, mostrar):
    frame = cv2.imread(str(ruta))
    if frame is None:
        print(f"[!] No se pudo leer {ruta}")
        return []
    res = modelo.predict(frame, conf=conf, verbose=False)[0]
    dets = dibujar(frame, res, modelo.names)
    destino = salida / f"{ruta.stem}_pred.jpg"
    cv2.imwrite(str(destino), frame)
    print(f"{ruta.name}: {len(dets)} detecciones -> {destino.relative_to(ROOT)}")
    for d in sorted(dets, key=lambda d: -d[1]):
        print(f"    {d[0]:<24} conf={d[1]:.2f}")
    if mostrar:
        cv2.imshow("Inferencia", reducir(frame))
        cv2.waitKey(0)
    return [(ruta.name, "", *d) for d in dets]


def procesar_video(modelo, ruta, salida, conf, mostrar):
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        print(f"[!] No se pudo abrir {ruta}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    destino = salida / f"{ruta.stem}_pred.mp4"
    writer = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    filas, n = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = modelo.predict(frame, conf=conf, verbose=False)[0]
        dets = dibujar(frame, res, modelo.names)
        filas += [(ruta.name, n, *d) for d in dets]
        writer.write(frame)
        n += 1
        if mostrar:
            cv2.imshow("Inferencia", reducir(frame))
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
    cap.release()
    writer.release()
    print(f"{ruta.name}: {n} frames, {len(filas)} detecciones -> {destino.relative_to(ROOT)}")
    return filas


def reducir(frame, max_ancho=1280):
    h, w = frame.shape[:2]
    return frame if w <= max_ancho else cv2.resize(frame, (max_ancho, int(h * max_ancho / w)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fuentes", nargs="*", help="imágenes, videos o carpetas (por defecto: datos_prueba/)")
    p.add_argument("--modelo", default=ROOT / "best.pt", type=Path)
    p.add_argument("--conf", default=0.25, type=float, help="umbral de confianza (por defecto 0.25)")
    p.add_argument("--salida", default=ROOT / "resultados", type=Path)
    p.add_argument("--show", action="store_true", help="mostrar cada resultado en una ventana")
    args = p.parse_args()

    fuentes = [Path(f) for f in args.fuentes] or [ROOT / "datos_prueba"]
    archivos = []
    for f in fuentes:
        archivos += sorted(x for x in f.iterdir() if x.suffix.lower() in IMG_EXT | VID_EXT) if f.is_dir() else [f]

    args.salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(args.modelo))
    print(f"Modelo: {args.modelo.name} | clases: {len(modelo.names)} | conf >= {args.conf}\n")

    filas = []
    for a in archivos:
        if a.suffix.lower() in VID_EXT:
            filas += procesar_video(modelo, a, args.salida, args.conf, args.show)
        else:
            filas += procesar_imagen(modelo, a, args.salida, args.conf, args.show)
    if args.show:
        cv2.destroyAllWindows()

    with (args.salida / "detecciones.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["archivo", "frame", "clase", "confianza", "x1", "y1", "x2", "y2"])
        for f in filas:
            w.writerow([*f[:3], f"{f[3]:.4f}", *f[4:]])
    print(f"\nDetecciones guardadas en {(args.salida / 'detecciones.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
