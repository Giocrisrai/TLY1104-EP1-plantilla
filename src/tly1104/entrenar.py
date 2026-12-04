"""Material de la asignatura.

Script de entrenamiento de EA1 (VAE y FCN) con corrida TRAZABLE: lo que la
EP1 exige para IL1.2 e IL2.2 («una corrida que el estudiante puede relanzar
desde el checkpoint y reproducir»).

Cada corrida deja en runs/<nombre>/:
    config.json        la configuración exacta con que se lanzó (y sus cambios al reanudar)
    metricas.csv       una fila por época
    checkpoint.pt      el último estado: modelo, optimizador, época y generadores aleatorios
    mejor.pt           el modelo de la mejor época según la métrica de validación
    tb/                registro de TensorBoard, solo si tensorboard está instalado

Uso (desde la raíz del repositorio):
    python -m tly1104.entrenar --config configs/vae.json
    python -m tly1104.entrenar --config configs/vae.json --latente 8 --nombre barrido_z8
    python -m tly1104.entrenar --reanudar runs/barrido_z8 --epocas 30
    python -m tly1104.entrenar --config configs/fcn.json --datos-sinteticos --epocas 1   # prueba de humo
(con PYTHONPATH=src; ver README).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import datos, metricas, modelos


class Registro:
    """CSV siempre; TensorBoard si está instalado (si no, avisa una vez y sigue)."""

    def __init__(self, carpeta: Path) -> None:
        self.csv = carpeta / "metricas.csv"
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(carpeta / "tb"))
        except ImportError:
            self.tb = None
            print("aviso: tensorboard no está instalado; se registra solo en metricas.csv", file=sys.stderr)

    def escribir(self, fila: dict) -> None:
        nuevo = not self.csv.exists()
        with self.csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(fila))
            if nuevo:
                w.writeheader()
            w.writerow(fila)
        if self.tb:
            for k, v in fila.items():
                if isinstance(v, (int, float)) and k != "epoca":
                    self.tb.add_scalar(k, v, fila["epoca"])
            self.tb.flush()


def _estado_numpy() -> tuple:
    """Estado de numpy en tipos que torch.load(weights_only=True) acepta."""
    nombre, claves, pos, gauss, cache = np.random.get_state()
    return (nombre, torch.from_numpy(claves.astype(np.int64)), int(pos), int(gauss), float(cache))


def fijar_semilla(semilla: int) -> None:
    random.seed(semilla); np.random.seed(semilla); torch.manual_seed(semilla)


def epoca_vae(modelo, cargador, opt, cfg, disp) -> dict:
    modelo.train()
    suma = {"perdida_reconstruccion": 0.0, "perdida_kl": 0.0}
    for (x,) in cargador:
        x = x.to(disp)
        logits, mu, logvar = modelo(x)
        rec, kl = modelos.perdida_vae(logits, x, mu, logvar, cfg["beta_kl"])
        opt.zero_grad(); (rec + kl).backward(); opt.step()
        suma["perdida_reconstruccion"] += rec.item() * len(x)
        suma["perdida_kl"] += kl.item() * len(x)
    n = len(cargador.dataset)
    return {k: round(v / n, 4) for k, v in suma.items()}


@torch.no_grad()
def validar_vae(modelo, cargador, disp) -> dict:
    modelo.eval()
    err, pix = 0.0, 0
    for (x,) in cargador:
        x = x.to(disp)
        mu, _ = modelo.codificar(x)
        rec = torch.sigmoid(modelo.decodificador(mu))
        err += torch.sum((rec - x) ** 2).item()
        pix += x.numel()
    return {"psnr_validacion": round(metricas.psnr_desde_ecm(err / pix), 3)}


def epoca_fcn(modelo, cargador, opt, cfg, disp) -> dict:
    modelo.train()
    suma = 0.0
    for x, y in cargador:
        x, y = x.to(disp), y.to(disp)
        perdida = torch.nn.functional.cross_entropy(modelo(x), y)
        opt.zero_grad(); perdida.backward(); opt.step()
        suma += perdida.item() * len(x)
    return {"perdida": round(suma / len(cargador.dataset), 4)}


@torch.no_grad()
def validar_fcn(modelo, cargador, cfg, disp) -> dict:
    modelo.eval()
    conf = torch.zeros(cfg["clases"], cfg["clases"], dtype=torch.long)
    for x, y in cargador:
        pred = modelo(x.to(disp)).argmax(1).cpu()
        conf += metricas.matriz_confusion(pred, y, cfg["clases"])
    ious = metricas.iou_por_clase(conf)
    fila = {"iou_medio_validacion": round(metricas.iou_medio(ious), 4)}
    nombres = cfg.get("nombres_clases") or [str(i) for i in range(cfg["clases"])]
    fila.update({f"iou_{n}": round(v, 4) for n, v in zip(nombres, ious)})
    return fila


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Entrenamiento trazable de EA1 (VAE / FCN)")
    p.add_argument("--config", type=Path)
    p.add_argument("--reanudar", type=Path, help="carpeta de una corrida en runs/")
    p.add_argument("--nombre")
    p.add_argument("--epocas", type=int, help="total de épocas (al reanudar, hasta cuál seguir)")
    p.add_argument("--latente", type=int)
    p.add_argument("--beta-kl", type=float, dest="beta_kl")
    p.add_argument("--lr", type=float)
    p.add_argument("--semilla", type=int)
    p.add_argument("--datos-sinteticos", action="store_true", help="datos diminutos, solo para humo")
    p.add_argument("--carpeta-runs", type=Path, default=Path("runs"))
    a = p.parse_args(argv)

    if a.reanudar:
        carpeta = a.reanudar
        cfg = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    elif a.config:
        cfg = json.loads(a.config.read_text(encoding="utf-8"))
    else:
        p.error("falta --config o --reanudar")
    for clave in ("epocas", "latente", "beta_kl", "lr", "semilla"):
        if getattr(a, clave) is not None:
            cfg[clave] = getattr(a, clave)
    cfg.setdefault("beta_kl", 1.0)
    if a.datos_sinteticos:
        cfg["datos_sinteticos"] = True
    if not a.reanudar:
        nombre = a.nombre or f"{cfg['tarea']}_{datetime.now():%Y%m%d-%H%M%S}_s{cfg['semilla']}"
        carpeta = a.carpeta_runs / nombre
        carpeta.mkdir(parents=True, exist_ok=False)
    (carpeta / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    fijar_semilla(cfg["semilla"])
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sint = cfg.get("datos_sinteticos", False)
    if cfg["tarea"] == "vae":
        ent, val = datos.imagenes_vae(cfg["datos"], sint, cfg["semilla"])
        modelo = modelos.VAE(cfg["latente"]).to(disp)
        entrenar, validar, metrica = epoca_vae, (lambda m, c: validar_vae(m, c, disp)), "psnr_validacion"
    elif cfg["tarea"] == "fcn":
        ent, val = datos.segmentacion(cfg["datos"], sint, cfg["semilla"], cfg["clases"])
        modelo = modelos.FCN(cfg["clases"], cfg.get("base_canales", 16)).to(disp)
        entrenar, validar, metrica = epoca_fcn, (lambda m, c: validar_fcn(m, c, cfg, disp)), "iou_medio_validacion"
    else:
        print(f"tarea desconocida: {cfg['tarea']}", file=sys.stderr)
        return 1
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(cfg["semilla"])
    cargador = DataLoader(ent, batch_size=cfg["lote"], shuffle=True, generator=gen)
    cargador_val = DataLoader(val, batch_size=cfg["lote"])

    inicio_epoca, mejor = 0, float("-inf")
    punto = carpeta / "checkpoint.pt"
    if a.reanudar and punto.exists():
        estado = torch.load(punto, map_location=disp, weights_only=True)  # solo tensores y tipos simples
        modelo.load_state_dict(estado["modelo"]); opt.load_state_dict(estado["optimizador"])
        inicio_epoca, mejor = estado["epoca"], estado["mejor"]
        torch.set_rng_state(estado["rng_torch"]); gen.set_state(estado["rng_cargador"])
        nombre_np, claves_np, *resto_np = estado["rng_numpy"]
        np.random.set_state((nombre_np, claves_np.numpy().astype(np.uint32), *resto_np))
        random.setstate((estado["rng_python"][0], tuple(estado["rng_python"][1]), estado["rng_python"][2]))
        print(f"reanudando {carpeta} desde la época {inicio_epoca}")

    registro = Registro(carpeta)
    for epoca in range(inicio_epoca + 1, cfg["epocas"] + 1):
        t0 = time.time()
        fila = {"epoca": epoca, **entrenar(modelo, cargador, opt, cfg, disp), **validar(modelo, cargador_val)}
        fila["segundos"] = round(time.time() - t0, 2)
        registro.escribir(fila)
        print(json.dumps(fila, ensure_ascii=False))
        if fila[metrica] > mejor:
            mejor = fila[metrica]
            torch.save(modelo.state_dict(), carpeta / "mejor.pt")
        torch.save({"modelo": modelo.state_dict(), "optimizador": opt.state_dict(), "epoca": epoca,
                    "mejor": mejor, "rng_torch": torch.get_rng_state(), "rng_cargador": gen.get_state(),
                    "rng_numpy": _estado_numpy(), "rng_python": random.getstate()}, punto)
    print(f"listo: {carpeta} · mejor {metrica} = {mejor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
