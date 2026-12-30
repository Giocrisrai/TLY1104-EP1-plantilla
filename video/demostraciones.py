"""Material de la asignatura.

Calcula lo que muestra el video con el código de la plantilla. No contiene ni insinúa los
modelos que se evalúan: para reanudar una corrida usa un clasificador mínimo que solo mira
el color de cada píxel. Cada afirmación se comprueba antes de dibujar.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from tly1104 import entrenar, metricas  # noqa: E402

EPOCAS, CORTE = 6, 3


def exigir(condicion, mensaje: str) -> None:
    if not condicion:
        raise SystemExit(f"El video afirmaría algo que no se cumple: {mensaje}")


class SoloColor(torch.nn.Module):
    """Una capa por píxel. Es un relleno para el video, no una red de segmentación."""

    def __init__(self, clases: int, base: int) -> None:
        super().__init__()
        self.capa = torch.nn.Conv2d(3, clases, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.capa(x)


def reanudar() -> dict:
    """Una corrida seguida, una cortada y reanudada, y una que perdió el orden de los datos."""
    original, entrenar.modelos.FCN = entrenar.modelos.FCN, SoloColor
    comun = ["--config", str(RAIZ / "configs" / "fcn.json"), "--datos-sinteticos", "--lr", "1.0"]
    try:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            runs = Path(tmp)
            comun += ["--carpeta-runs", tmp]
            entrenar.main([*comun, "--epocas", str(EPOCAS), "--nombre", "seguida"])
            for nombre in ("cortada", "incompleta"):
                entrenar.main([*comun, "--epocas", str(CORTE), "--nombre", nombre])
            punto = runs / "incompleta" / "checkpoint.pt"
            estado = torch.load(punto, weights_only=True)
            estado["rng_cargador"] = torch.Generator().manual_seed(1).get_state()
            torch.save(estado, punto)
            for nombre in ("cortada", "incompleta"):
                entrenar.main(["--reanudar", str(runs / nombre), "--epocas", str(EPOCAS)])
            perdidas = {}
            for nombre in ("seguida", "cortada", "incompleta"):
                with (runs / nombre / "metricas.csv").open(encoding="utf-8") as f:
                    perdidas[nombre] = [f"{float(fila['perdida']):.4f}" for fila in csv.DictReader(f)]
    finally:
        entrenar.modelos.FCN = original
    exigir(perdidas["seguida"] == perdidas["cortada"], "reanudar reproduce la corrida")
    igual = [a == b for a, b in zip(perdidas["seguida"], perdidas["incompleta"])]
    exigir(all(igual[:CORTE]) and not any(igual[CORTE:]), "sin el estado completo se desvía")
    return {"cut": CORTE, "runs": list(perdidas.values())}


def psnr() -> dict:
    """Una cara dibujada por el video, con cada vez más ruido, medida con la función del curso."""
    yy, xx = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")

    def disco(y, x, r):
        return ((yy - y) ** 2 + (xx - x) ** 2).sqrt() < r

    cara = 0.12 + 0.68 * disco(13.5, 13.5, 11.5).float()
    boca = disco(14, 13.5, 7.5) & ~disco(12.5, 13.5, 7.5) & (yy > 15)
    cara[disco(10, 9.5, 1.8) | disco(10, 17.5, 1.8) | boca] = 0.15
    ruido = torch.randn(28, 28, generator=torch.Generator().manual_seed(7))
    casos = []
    for nivel in (0.0316, 0.1, 0.316):
        imagen = cara + nivel * ruido  # sin recortar a [0, 1]: el error queda exacto
        valor = metricas.psnr_desde_ecm(((imagen - cara) ** 2).mean().item())
        casos.append({"pixels": imagen.clamp(0, 1).mul(255).round().int().tolist(), "db": valor})
    saltos = [a["db"] - b["db"] for a, b in zip(casos, casos[1:])]
    exigir(all(abs(s - 10) < 0.1 for s in saltos), "10 dB menos son 10 veces más error")
    return {"original": cara.mul(255).round().int().tolist(), "cases": casos}


def iou() -> dict:
    """Un mapa inventado y una predicción que se salta el camino y el invernadero."""
    real = torch.zeros(24, 32, dtype=torch.long)  # 0 = suelo
    real[2:12, 2:14] = 1  # cultivo
    real[2:11, 19:30] = 2  # frutal
    real[17:23, 3:20] = 3  # agua
    real[13:15, :] = 4  # camino
    real[17:21, 24:28] = 5  # invernadero
    prediccion = real.clone()
    prediccion[(real == 4) | (real == 5)] = 0
    confusion = metricas.matriz_confusion(prediccion, real, 6)
    por_clase = metricas.iou_por_clase(confusion)
    aciertos = (prediccion == real).float().mean().item()
    exigir(aciertos > 0.88 and por_clase[4] == por_clase[5] == 0, "buen total, dos clases en cero")
    return {
        "names": ["Bare soil", "Crop", "Orchard", "Water", "Road", "Greenhouse"],
        "real": real.tolist(),
        "predicted": prediccion.tolist(),
        "accuracy": aciertos,
        "iou": por_clase,
        "mean": metricas.iou_medio(por_clase),
    }


def calcular() -> dict:
    return {"resume": reanudar(), "psnr": psnr(), "iou": iou()}


if __name__ == "__main__":
    d = calcular()
    print(json.dumps(d["resume"]))
    print([c["db"] for c in d["psnr"]["cases"]], d["iou"]["accuracy"], d["iou"]["iou"], d["iou"]["mean"])
