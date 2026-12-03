# Detección de madurez de cultivos en Minecraft con YOLOv8 y OpenCV

Proyecto final del Taller de Introducción a Visión por Computadora (Universidad del Bío-Bío).

**Integrantes:**

- Matias Muñoz ([kotonitro](https://github.com/kotonitro))
- Jose Hormazabal ([jose-hf](https://github.com/jose-hf))

## Descripción del proyecto

Un modelo de detección de objetos que localiza cultivos en capturas de Minecraft e identifica **en qué etapa de crecimiento está cada uno**.
Así se puede saber de un vistazo qué parte del huerto ya se puede cosechar.

El modelo distingue **12 clases**: 4 cultivos × 3 etapas.

| Cultivo | Etapas |
|---|---|
| Bayas | `bayas_inicial`, `bayas_crecimiento`, `bayas_listo` |
| Papa | `papa_inicial`, `papa_crecimiento`, `papa_listo` |
| Trigo | `trigo_inicial`, `trigo_crecimiento`, `trigo_listo` |
| Zanahoria | `zanahoria_inicial`, `zanahoria_crecimiento`, `zanahoria_listo` |

El proyecto tiene dos partes:

1. **Entrenamiento (Avance 3).** Se entrenaron YOLOv8n y YOLOv8s con un dataset propio etiquetado en Roboflow: 284 imágenes y 4.952 objetos sacados de grabaciones del juego.
   Se eligió **YOLOv8s** por tener el mayor mAP50-95 en validación, y sus pesos son `best.pt`.
2. **Pipeline de inferencia (entrega final).** `inference.py` carga `best.pt` con Ultralytics y lo ejecuta sobre imágenes o videos **que no forman parte del dataset**.
   Dibuja las cajas, la clase y la confianza **solo con OpenCV** (`cv2.rectangle`, `cv2.putText`). Cada cultivo tiene su propio color, y el tono cambia según la etapa.

## Librerías necesarias

- [Ultralytics](https://pypi.org/project/ultralytics/): carga del modelo YOLOv8 e inferencia. Instala también PyTorch, NumPy y las demás dependencias.
- [OpenCV](https://pypi.org/project/opencv-python/) (`opencv-python`): lectura de imágenes y videos, dibujo de las detecciones, guardado y visualización.
- `argparse`, `csv` y `pathlib`: biblioteca estándar de Python (argumentos, CSV de detecciones y rutas).
- *(Opcional, solo para `experimentos/`)* [SAHI](https://pypi.org/project/sahi/): inferencia por cortes. No hace falta para `inference.py`.

Versiones con las que se probó: Python 3.12, ultralytics 8.4.215, opencv-python 5.0.0, torch 2.9.1.

### Instalación

**1.** Crear un entorno virtual:

```bash
python -m venv .venv
```

**2.** Activarlo:

```bash
# Windows (CMD)
.venv\Scripts\activate.bat
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

**3.** Instalar las dependencias:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> El modelo funciona en CPU sin cambios. Para usar GPU basta con tener instalada la versión de PyTorch adecuada (CUDA o ROCm).
> Este proyecto se entrenó en una AMD Radeon RX 9070 XT con PyTorch ROCm en Windows. En esa plataforma `inference.py` desactiva MIOpen automáticamente: ver la sección [Entrenamiento](#entrenamiento-avance-3).

## Estructura del repositorio

```
├── inference.py              # Pipeline de inferencia (Ultralytics + dibujo con OpenCV)
├── best.pt                   # Modelo YOLOv8s entrenado (Avance 3)
├── requirements.txt          # Dependencias
├── datos_prueba/             # Imágenes nuevas, fuera del dataset, usadas para evaluar
│   ├── 2026-11-16_*.png      #   5 capturas de Minecraft de noche
│   └── control_otro_juego.png#   imagen de otro juego (control negativo)
├── resultados/               # Salida de inference.py
│   ├── *_pred.jpg            #   imágenes anotadas con OpenCV
│   └── detecciones.csv       #   clase, confianza y caja de cada detección
├── experimentos/             # Experimento adicional (no usado en el pipeline): SAHI y XAI/EigenCAM
└── entrenamiento/            # Material del Avance 3
    ├── entrenar.py           #   lanzador de Ultralytics (desactiva MIOpen en GPUs AMD)
    ├── preparar_dataset.py   #   genera data.yaml y cuenta instancias por clase
    ├── data.yaml             #   configuración del dataset (12 clases)
    ├── *.csv                 #   métricas, comparativa n vs s, TP/FP/FN
    └── graficas/             #   curvas de entrenamiento, PR, F1 y matriz de confusión
```

## Uso

```bash
# Procesa todas las imágenes y videos de datos_prueba/ y guarda el resultado en resultados/
python inference.py

# Una imagen o un video concretos, mostrando el resultado en una ventana (ESC para cerrar el video)
python inference.py datos_prueba/2026-11-16_11.46.09.png --show
python inference.py mi_video.mp4 --show

# Cambiar el umbral de confianza (por defecto 0.25)
python inference.py --conf 0.4
```

Por cada archivo se guarda una copia anotada en `resultados/` (`*_pred.jpg` para imágenes, `*_pred.mp4` para videos).
Todas las detecciones se listan en `resultados/detecciones.csv`.

## Ejemplo de inferencia

![Trigo listo y en crecimiento detectado de noche](resultados/2026-11-16_11.46.09_pred.jpg)

*Trigo en crecimiento (0.71) y trigo maduro de noche. Las cajas, etiquetas y confianzas están dibujadas con OpenCV.*

![Brotes de zanahoria en etapa inicial](resultados/2026-11-16_11.45.28_pred.jpg)

*Brotes en etapa inicial (`zanahoria_inicial`, 0.82 y 0.64) y un falso positivo (`papa_crecimiento`, 0.28) en el follaje de un árbol, en el borde derecho.*

## Evaluación con datos nuevos

### Imágenes elegidas y por qué son desafiantes

Las imágenes de `datos_prueba/` se capturaron después del entrenamiento y **no pertenecen al dataset**. Se eligieron porque cambian a propósito las condiciones con las que se entrenó el modelo:

- **De noche.** Las capturas de prueba tienen un brillo medio (canal V de HSV) de 39–52, frente a 97 en el dataset, donde el 80 % de las imágenes es más luminoso que cualquiera de las de prueba.
  De noche se pierde el color, que es justo lo que separa una etapa de otra: el amarillo del trigo maduro y el naranja de la zanahoria lista.
- **Cultivos lejanos y pequeños.** En las capturas de 2560×1440 px algunos cultivos ocupan menos de 100 px. El modelo trabaja a 640 px, así que esos cultivos quedan en unos pocos píxeles.
- **Escena con distractores.** Hay follaje de árboles, pasto, flores y agua, todos de colores parecidos a las plantas.
- **Control negativo.** `control_otro_juego.png` es de otro juego (low-poly, con mucho pasto y árboles) y no tiene ningún cultivo de Minecraft. Sirve para ver si el modelo inventa detecciones.

### Resultados por imagen (umbral 0.25)

| Imagen | Detecciones | Comentario |
|---|---|---|
| `11.45.28` | 4× `zanahoria_inicial` (0.82, 0.64, 0.34, 0.25), 1× `papa_crecimiento` (0.28) | Los brotes cercanos se detectan bien en etapa inicial. `papa_crecimiento` es un **falso positivo** sobre el follaje de un árbol. |
| `11.46.09` | `trigo_crecimiento` (0.71), `trigo_listo` (0.47) + `trigo_crecimiento` (0.40) en la **misma** caja, `zanahoria_inicial` (0.46) | El trigo verde se detecta bien. El trigo maduro sale con dos clases a la vez. La planta frondosa junto al agua sale como `zanahoria_inicial` (etapa equivocada), y **no se detectan** las zanahorias listas, con la raíz naranja visible, ni las papas de al lado. |
| `11.46.18` | ninguna | **Falso negativo total.** El huerto completo está al fondo y cada cultivo mide unos 40–60 px. |
| `11.46.42` | `trigo_listo` (0.57), `papa_crecimiento` (0.32) | Trigo maduro correcto. Se detecta una sola planta del grupo de papas y zanahorias, y otra vez faltan las zanahorias listas. |
| `11.46.47` | `trigo_listo` (0.36) | Trigo maduro correcto a media distancia, con poca confianza. El resto del huerto, más lejos, no se detecta. |
| `control_otro_juego` | ninguna | **Correcto.** No inventa cultivos en un juego distinto, aunque la imagen esté llena de pasto y árboles. |

### Análisis de desempeño

**Aciertos**

- **El modelo reconoce bien el trigo y los brotes cuando están cerca.** El trigo maduro sale como `trigo_listo` en las 3 imágenes donde aparece cerca (0.36–0.57).
  Es una buena señal, porque en el test del Avance 3 `trigo_listo` tuvo recall 0 con solo 8 ejemplos. El modelo sí aprendió la forma de la clase, aunque con poca seguridad.
- **Tiene pocos falsos positivos.** Hubo 1 claro en 6 imágenes y ninguno en la imagen de otro juego. Cuando el modelo duda, prefiere no detectar.
- **La etapa inicial se generaliza bien** de día a noche: las detecciones con más confianza de toda la prueba (0.82 y 0.64) son brotes iniciales.

**Fallos y limitaciones**

- **La noche baja mucho la confianza.** Ninguna detección del trigo maduro pasa de 0.6. Con un umbral de 0.5 solo quedarían 4 detecciones en total, así que se usó 0.25 para recuperar los aciertos, aceptando más riesgo de falsos positivos.
  El modelo depende del color para separar etapas, y el color es justo lo que la oscuridad altera.
- **No detectó ni una vez `zanahoria_listo`**, aunque en el test diurno es una de sus mejores clases (mAP50 0.857). De noche el naranja de la raíz pierde contraste, y la planta se confunde con zanahoria o papa en etapas anteriores.
- **Confunde etapas cercanas.** El mismo trigo maduro recibe dos clases a la vez (`trigo_listo` 0.47 y `trigo_crecimiento` 0.40).
  Pasa porque el NMS de YOLO es por clase, así que las dos cajas sobreviven. Es la misma confusión entre etapas vecinas que mostró la matriz de confusión del Avance 3.
- **Los objetos pequeños y lejanos no se detectan.** El huerto de `11.46.18` desaparece por completo.
  Al reducir la imagen de 2560 px a 640 px, cada cultivo queda en unos 10–15 px. Inferir a mayor resolución (`imgsz=1280`) o en mosaicos podría ayudar.
- **Hay pocas detecciones cuando las plantas están juntas.** Varios cultivos pegados en un mismo bloque de tierra suelen terminar en una sola caja, o en ninguna.

**Cómo se podría mejorar:** agregar al dataset capturas de noche y de cultivos lejanos, conseguir más ejemplos de `trigo_inicial` y `trigo_listo` (las clases con menos datos), y subir la *augmentation* de brillo (`hsv_v`) manteniendo `hsv_h=0`, para no cambiar el tono, que es lo que distingue las etapas.

## Experimento adicional: SAHI y XAI

> **Esto es solo un experimento: no forma parte del pipeline principal.** `inference.py` y los resultados de arriba usan la inferencia estándar.
> SAHI no mejoró las métricas en el test, así que no se adoptó (ver la [conclusión](#conclusión-del-experimento)). Se deja documentado como análisis complementario.

Se probaron dos técnicas para atacar los fallos de la sección anterior. Los scripts están en `experimentos/` y necesitan una dependencia extra (`pip install sahi`):

| Script | Qué hace |
|---|---|
| `evaluar_sahi.py` | Compara inferencia estándar vs. SAHI sobre el **test del dataset** (17 imágenes con etiquetas reales). Escribe `resultados_eval_sahi.csv`. |
| `sahi_inferencia.py` | Aplica SAHI a las capturas nuevas de 2560×1440 y guarda el resultado en `resultados_sahi/`. |
| `xai_eigencam.py` | Calcula mapas de calor EigenCAM (XAI) sobre las capturas nuevas y los guarda en `resultados_xai/`. |

```bash
pip install sahi
python experimentos/evaluar_sahi.py --dataset ruta/al/dataset   # necesita el dataset de Roboflow
python experimentos/sahi_inferencia.py
python experimentos/xai_eigencam.py
```

### SAHI (Slicing Aided Hyper Inference)

SAHI corta la imagen en ventanas solapadas (20 %), predice cada ventana por separado y fusiona las cajas con las de la predicción de la imagen completa (GREEDYNMM).
Así los objetos pequeños se ven más grandes. La idea era recuperar el huerto lejano que la inferencia normal no detectaba.

**Test del dataset (imágenes de 640×640).** P/R a conf 0.25 con IoU ≥ 0.5 y la misma clase; mAP con conf 0.01.

| Método | P | R | F1 | TP | FP | FN | mAP50 | mAP50-95 | s/imagen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Estándar (640)** | **0.749** | **0.645** | **0.693** | 209 | **70** | 115 | **0.650** | **0.287** | **0.13** |
| SAHI corte 320 | 0.569 | 0.627 | 0.596 | 203 | 154 | 121 | 0.568 | 0.225 | 0.36 |
| SAHI corte 320, fusión agnóstica | 0.631 | 0.580 | 0.605 | 188 | 110 | 136 | 0.561 | 0.223 | 0.30 |
| SAHI corte 480 | 0.656 | 0.630 | 0.643 | 204 | 107 | 120 | 0.636 | 0.257 | 0.17 |
| SAHI corte 480, fusión agnóstica | 0.691 | 0.602 | 0.644 | 195 | 87 | 129 | 0.606 | 0.249 | 0.18 |

*La fila estándar reproduce exactamente los TP/FP/FN del Avance 3. El mAP sale algo menor que el de `yolo val` (0.665) porque se calcula con conf ≥ 0.01 en vez de 0.001.*

**En el test, SAHI no mejora: empeora todas las métricas.** Hay tres razones:

- Las imágenes del test ya están reducidas a 640 px, así que cortarlas no agrega detalle, solo agranda píxeles.
- Al cortar, una planta puede quedar partida entre dos ventanas, y cada mitad genera una caja propia: los FP pasan de 70 a 107–154.
- El modelo se entrenó con cuadros completos. En un recorte ampliado, los cultivos tienen un tamaño que el modelo casi no vio al entrenar.

**Capturas nuevas de alta resolución (2560×1440, corte 640, conf 0.25).** Aquí el resultado es distinto:

| Imagen | Detecciones estándar | Detecciones SAHI |
|---|---:|---:|
| `11.45.28` | 5 | 13 |
| `11.46.09` | 4 | 13 |
| `11.46.18` | **0** | **7** |
| `11.46.42` | 2 | 11 |
| `11.46.47` | 1 | 9 |
| `control_otro_juego` | 0 | 0 |

| Estándar: 0 detecciones | SAHI: encuentra el huerto lejano |
|---|---|
| ![estandar](resultados/2026-11-16_11.46.18_pred.jpg) | ![sahi](experimentos/resultados_sahi/2026-11-16_11.46.18_sahi.jpg) |

- **Mejora (recall).**
  - Recupera el huerto del fondo de `11.46.18`, con `trigo_listo` 0.51 y `bayas_listo` 0.60 en el arbusto de bayas.
  - Detecta los arbustos de bayas con fruto rojo de `11.46.42` y `11.46.47` (`bayas_listo` hasta 0.73), que antes no aparecían.
  - Por primera vez detecta `zanahoria_listo` (0.47–0.76).
  - La imagen de control sigue en 0.
- **Empeora (precisión).**
  - El pasto seco de la sabana del fondo sale como `trigo_listo` (0.32–0.53).
  - El follaje y las raíces de los árboles salen como `bayas_inicial` (¡0.82!), `trigo_inicial` o `papa_crecimiento`.
  - La misma planta recibe dos clases a la vez (por ejemplo `zanahoria_inicial` + `trigo_inicial`). Con `--agnostico` se fusionan esas cajas.

**Conclusión SAHI:** sirve cuando la imagen original tiene **mucha más resolución que la de entrada del modelo** y los objetos son pequeños.
No sirve para imágenes que ya son de 640 px como las del dataset. En la práctica cambia precisión por recall. Para que valga la pena habría que acompañarlo de un umbral de confianza más alto (≈0.5) y, sobre todo, **entrenar con recortes** (*slicing* también en el entrenamiento), para que el modelo vea cultivos a esa escala y aprenda a rechazar pasto y follaje.

### XAI: EigenCAM

XAI no cambia las métricas: sirve para **explicar** las decisiones del modelo.

EigenCAM toma las activaciones de las tres salidas del cuello de YOLOv8 (capas 15, 18 y 21, que alimentan la cabeza de detección) y proyecta su componente principal como mapa de calor. Rojo indica la zona que más activa al modelo; azul, la que ignora.
EigenCAM no depende de la clase: muestra qué zonas le "llaman la atención" al modelo en general, no por qué eligió una clase concreta.

| Huerto lejano (`11.46.18`): 0 detecciones | Imagen diurna del test: 41 detecciones |
|---|---|
| ![xai lejos](experimentos/resultados_xai/2026-11-16_11.46.18_eigencam.jpg) | ![xai test](experimentos/resultados_xai/test_diurno_eigencam.jpg) |

Lo que muestran los mapas:

- **El modelo sí ve el huerto lejano.** En `11.46.18`, la zona de máxima activación es justamente la hilera de cultivos del fondo, aunque no haya ninguna detección.
  Eso confirma que el fallo es de **escala/resolución** (las cajas no alcanzan el umbral), no de que el modelo no reconozca los cultivos. Es la justificación de SAHI, y coincide con que SAHI sí los encuentra.
- **De noche se distrae con el fondo.** En `11.46.09` el trigo cercano casi no activa el mapa, mientras que el follaje de los árboles y el horizonte sí.
  Explica las confianzas bajas (≤ 0.71) y por qué SAHI genera falsos positivos justo sobre árboles y raíces: ya eran zonas que activaban al modelo.
- **De día se concentra en los cultivos.** En la imagen de test diurna, la activación se concentra en las hileras de cultivos y el resto queda en azul. El contraste con la noche muestra que el problema es de **dominio (iluminación)**, no de arquitectura.
- En la imagen de control hay activación difusa en árboles y pasto, pero nada llega a ser una detección.

### Conclusión del experimento

| Técnica | ¿Mejora los resultados? |
|---|---|
| SAHI | **En el test (640 px): no.** F1 baja de 0.693 a 0.60–0.64 y mAP50 de 0.650 a 0.57–0.64. **En capturas de alta resolución: sí en recall** (detecta el huerto lejano, bayas y zanahorias listas), pero con más falsos positivos. |
| XAI (EigenCAM) | No cambia las métricas (no es su objetivo). Sí permitió diagnosticar que los fallos vienen de la **escala** y de la **iluminación nocturna**. |

El pipeline principal (`inference.py`) se mantiene con inferencia estándar. La mejora con más potencial es reentrenar con capturas nocturnas y con recortes de cultivos lejanos.

## Entrenamiento (Avance 3)

Comando usado, con YOLOv8s preentrenado en COCO:

```bash
python entrenamiento/entrenar.py detect train model=yolov8s.pt data=entrenamiento/data.yaml epochs=150 patience=30 imgsz=640 batch=16 hsv_h=0.0 amp=False seed=0 device=0
```

`entrenar.py` hace lo mismo que el comando `yolo`, pero antes pone `torch.backends.cudnn.enabled = False`.
En PyTorch ROCm para Windows, MIOpen falla al compilar el kernel de BatchNorm (`HIPRTC_ERROR_COMPILATION`) y el entrenamiento se cuelga. Sin MIOpen, PyTorch usa sus kernels HIP nativos y el entrenamiento corre en la GPU.

| Split | Imágenes | Instancias |
|---|---:|---:|
| train | 249 | 4.329 |
| valid | 18 | 299 |
| test | 17 | 324 |

| Modelo | VAL mAP50 | VAL mAP50-95 | TEST P | TEST R | TEST mAP50 | TEST mAP50-95 | Tiempo |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.769 | 0.386 | 0.801 | 0.572 | 0.664 | 0.300 | 13,8 min |
| **YOLOv8s (elegido)** | **0.791** | **0.392** | 0.713 | 0.581 | **0.665** | **0.302** | 18,9 min |

Métricas por clase en `entrenamiento/metricas_test_por_clase_run_s.csv`. Gráficas:

| Curvas de entrenamiento | Matriz de confusión normalizada (test) |
|---|---|
| ![results](entrenamiento/graficas/results.png) | ![confusion](entrenamiento/graficas/confusion_matrix_normalized.png) |

Dataset: Roboflow `minecraft-visi-2026-2`, versión 1 (privado, no incluido en el repositorio).
