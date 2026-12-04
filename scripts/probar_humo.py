"""Material de la asignatura.

Prueba de humo de la plantilla, en CPU y con datos sintéticos diminutos
(menos de un minuto). Antes que nada, dice qué partes de `src/tly1104/modelos.py`
siguen sin completar (los «TODO» del VAE y de la FCN): mientras falten, la
prueba no pasa. Con los modelos completos comprueba tres cosas:

  1. el VAE y la FCN entrenan una época y escriben metricas.csv y checkpoint.pt;
  2. reanudar desde el checkpoint sigue en la época siguiente;
  3. 2 épocas seguidas == 1 época + reanudar 1 época (mismas métricas): la
     corrida es reproducible desde el checkpoint, que es lo que la EP1 exige.

Uso, desde la raíz del repositorio:
    python scripts/probar_humo.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from tly1104 import entrenar  # noqa: E402


def filas(carpeta: Path) -> list[dict]:
    with (carpeta / "metricas.csv").open(encoding="utf-8") as f:
        return [{k: v for k, v in fila.items() if k != "segundos"} for fila in csv.DictReader(f)]


def main() -> int:
    faltan = []
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp)
        for tarea in ("vae", "fcn"):
            try:
                _probar(tarea, runs)
            except NotImplementedError as e:
                faltan.append(f"{tarea}: {e}")
    for f in faltan:
        print(f"FALTA {f}")
    if faltan:
        print("Completa los TODO de src/tly1104/modelos.py y vuelve a correr esta prueba.")
        return 1
    return 0


def _probar(tarea: str, runs: Path) -> None:
    """Entrena, corta, reanuda y compara: 2 épocas seguidas == 1 época + reanudar 1."""
    cfg = str(RAIZ / "configs" / f"{tarea}.json")
    base = ["--config", cfg, "--datos-sinteticos", "--carpeta-runs", str(runs)]
    assert entrenar.main(base + ["--epocas", "2", "--nombre", f"{tarea}_seguida"]) == 0
    assert entrenar.main(base + ["--epocas", "1", "--nombre", f"{tarea}_partida"]) == 0
    assert entrenar.main(["--reanudar", str(runs / f"{tarea}_partida"), "--epocas", "2"]) == 0
    seguida, partida = filas(runs / f"{tarea}_seguida"), filas(runs / f"{tarea}_partida")
    assert [f["epoca"] for f in partida] == ["1", "2"], partida
    assert seguida == partida, f"{tarea}: reanudar no reproduce la corrida\n{seguida}\n{partida}"
    print(f"OK {tarea}: entrena, guarda checkpoint y reanudar reproduce la corrida")


if __name__ == "__main__":
    sys.exit(main())
