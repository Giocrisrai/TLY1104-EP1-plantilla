"""Material de la asignatura.

Carga de datos de EA1. Dos formatos, los de los Anexos 1 y 2 de la EP1, y un
modo sintético diminuto solo para comprobar que el código corre (no sirve para
alcanzar ningún umbral).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


def imagenes_vae(ruta: str | Path, sinteticos: bool = False, semilla: int = 0) -> tuple[TensorDataset, TensorDataset]:
    """(entrenamiento, validación) de imágenes 1x28x28 en [0, 1]."""
    if sinteticos:
        g = torch.Generator().manual_seed(semilla)
        yy, xx = torch.meshgrid(torch.arange(28.), torch.arange(28.), indexing="ij")
        c = torch.rand(256, 2, generator=g) * 16 + 6
        r = torch.rand(256, 1, 1, generator=g) * 5 + 3
        x = (((yy - c[:, 0, None, None]) ** 2 + (xx - c[:, 1, None, None]) ** 2) < r ** 2).float().unsqueeze(1)
        return TensorDataset(x[:200]), TensorDataset(x[200:])
    with np.load(ruta, allow_pickle=False) as d:
        xe = torch.tensor(d["x_entrenamiento"], dtype=torch.float32).unsqueeze(1) / 255
        xv = torch.tensor(d["x_validacion"], dtype=torch.float32).unsqueeze(1) / 255
    return TensorDataset(xe), TensorDataset(xv)


def _carpeta_segmentacion(carpeta: Path) -> TensorDataset:
    from PIL import Image
    archivos = sorted((carpeta / "imagenes").glob("*.png"))
    if not archivos:
        raise FileNotFoundError(f"sin imágenes en {carpeta / 'imagenes'}")
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in archivos])
    y = np.stack([np.asarray(Image.open(carpeta / "mascaras" / f.name)) for f in archivos])
    # La MISMA normalización en entrenamiento y validación (atasco frecuente del PMD).
    return TensorDataset(torch.tensor(x).permute(0, 3, 1, 2).float() / 255, torch.tensor(y).long())


def segmentacion(ruta: str | Path, sinteticos: bool = False, semilla: int = 0,
                 clases: int = 6) -> tuple[TensorDataset, TensorDataset]:
    """(entrenamiento, validación): imágenes 3xHxW en [0, 1] y máscaras HxW de índices."""
    if sinteticos:
        g = torch.Generator().manual_seed(semilla)
        y = torch.randint(0, clases, (40, 8, 8), generator=g).repeat_interleave(4, 1).repeat_interleave(4, 2)
        colores = torch.rand(clases, 3, generator=g)
        x = colores[y].permute(0, 3, 1, 2) + 0.05 * torch.randn(40, 3, 32, 32, generator=g)
        return TensorDataset(x[:32], y[:32]), TensorDataset(x[32:], y[32:])
    ruta = Path(ruta)
    return _carpeta_segmentacion(ruta / "entrenamiento"), _carpeta_segmentacion(ruta / "validacion")
