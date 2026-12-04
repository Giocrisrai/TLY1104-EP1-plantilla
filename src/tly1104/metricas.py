"""Material de la asignatura.

Métricas de la EP1, con la definición que fija la pauta:

    PSNR (IL1.2)  10·log10(1 / ECM), ECM promediado sobre TODOS los píxeles de
                  validación, imágenes en [0, 1]. No es la media de los PSNR
                  por imagen: esa da otra cifra.
    IoU (IL2.2)   por clase, acumulado sobre todos los píxeles de validación
                  con una matriz de confusión; IoU medio = media simple de las
                  clases presentes. Se reporta SIEMPRE por clase.
"""

from __future__ import annotations

import math

import torch


def psnr_desde_ecm(ecm: float) -> float:
    return float("inf") if ecm <= 0 else 10 * math.log10(1.0 / ecm)


def matriz_confusion(pred: torch.Tensor, real: torch.Tensor, clases: int) -> torch.Tensor:
    """Matriz (clases x clases): filas = real, columnas = predicha."""
    indice = real.reshape(-1).long() * clases + pred.reshape(-1).long()
    return torch.bincount(indice, minlength=clases * clases).reshape(clases, clases)


def iou_por_clase(confusion: torch.Tensor) -> list[float]:
    inter = confusion.diag().double()
    union = confusion.sum(0).double() + confusion.sum(1).double() - inter
    return [float(i / u) if u > 0 else float("nan") for i, u in zip(inter, union)]


def iou_medio(ious: list[float]) -> float:
    validos = [v for v in ious if not math.isnan(v)]
    return sum(validos) / len(validos) if validos else float("nan")
