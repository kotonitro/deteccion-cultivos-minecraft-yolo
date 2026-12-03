"""Lanzador de Ultralytics para Radeon en Windows (ROCm 7.2.1).

Uso: igual que el comando `yolo`, pero con `python entrenar.py` delante, p. ej.:
    python entrenar.py detect train model=yolov8n.pt data=coco8.yaml epochs=3 device=0

Por qué existe: en el build de PyTorch ROCm para Windows, MIOpen intenta compilar
en tiempo de ejecución (HIPRTC) su kernel de BatchNorm y falla porque no encuentra
la cabecera C++ <type_traits> ("HIPRTC_ERROR_COMPILATION", "miopenStatusUnknownError")
y el proceso se queda colgado. Desactivando el backend MIOpen (torch.backends.cudnn),
PyTorch usa sus kernels HIP nativos para conv/batchnorm y el entrenamiento funciona en la GPU.
"""
import torch

torch.backends.cudnn.enabled = False  # no usar MIOpen (ver docstring)

if __name__ == "__main__":  # guard necesario en Windows para los workers del dataloader
    from ultralytics.cfg import entrypoint

    entrypoint()  # lee sys.argv igual que el ejecutable `yolo`
