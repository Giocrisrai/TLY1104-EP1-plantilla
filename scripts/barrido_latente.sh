#!/usr/bin/env bash
# Material de la asignatura.
# Barrido de dimensión latente del VAE (IL1.3, evidencia E4). Misma semilla y
# mismas épocas en todas las corridas: solo cambia la dimensión latente.
# El rango (4, 8, 16, 32) es el que exige la tabla de la EP1 (IL1.3: «el barrido
# cubre al menos las dimensiones latentes 4, 8, 16 y 32»). Las corridas se
# hacen en el bloque de taller, con CPU y checkpoints como contingencia.
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCAS="${EPOCAS:-20}"
for Z in 4 8 16 32; do
  PYTHONPATH=src python -m tly1104.entrenar --config configs/vae.json \
    --latente "$Z" --epocas "$EPOCAS" --nombre "barrido_z${Z}"
done
python - <<'PY'
import csv, pathlib
print("| dimensión latente | factor de compresión vs 784 px | PSNR validación (dB) |")
print("|---|---|---|")
for z in (4, 8, 16, 32):
    filas = list(csv.DictReader(open(pathlib.Path("runs") / f"barrido_z{z}" / "metricas.csv", encoding="utf-8")))
    print(f"| {z} | {784 / z:.0f}x | {max(float(f['psnr_validacion']) for f in filas):.2f} |")
PY
