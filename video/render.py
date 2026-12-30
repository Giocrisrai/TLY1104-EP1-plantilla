"""Material de la asignatura.

Genera el video explicativo (en inglés) de la plantilla. Los estudiantes no lo necesitan.

    pip install playwright && playwright install chromium      # además necesita ffmpeg
    python video/render.py explainer.mp4

Lo que se ve lo calcula video/demostraciones.py con las métricas y el entrenamiento de src/tly1104.
"""

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from playwright.sync_api import sync_playwright

from demostraciones import calcular

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
FPS = 30
ESCALA = 4 / 3  # diseño de 1920x1080 -> 2560x1440 píxeles
PROCESOS = 4


def ejecutar(comando: str, codigo: int) -> str:
    """Devuelve la salida; si el código de salida no es el esperado, no hay video."""
    r = subprocess.run(comando, shell=True, capture_output=True, text=True, cwd=RAIZ, timeout=120)
    if r.returncode != codigo:
        raise SystemExit(f"Falló: {comando}\n{r.stdout[-300:]}{r.stderr[-600:]}")
    return r.stdout


def preparar_escenas() -> list[dict]:
    escenas = json.loads((AQUI / "scenes.json").read_text(encoding="utf-8"))["scenes"]
    datos = calcular()
    for escena in escenas:
        if nombre := escena.pop("from", None):
            escena[nombre] = datos[nombre]
        for paso in escena.get("terminal", []):
            salida = ejecutar(paso["cmd"], paso.pop("exit", 0))
            if paso.pop("expect") not in salida:
                raise SystemExit(f"Salida inesperada de: {paso['cmd']}\n{salida[-300:]}")
            paso["lines"] = salida.rstrip().split("\n")
    return escenas


# --- Dibujo --------------------------------------------------------------------


def abrir_navegador(p):
    return p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)


def abrir_escenas(navegador, escenas):
    pagina = navegador.new_page(
        viewport={"width": 1920, "height": 1080}, device_scale_factor=ESCALA
    )
    pagina.goto((AQUI / "player.html").as_uri())
    total = pagina.evaluate("data => build(data)", escenas)
    pagina.evaluate("() => document.fonts.ready.then(() => true)")
    return pagina, total


def dibujar_parte(args) -> None:
    escenas, carpeta, proceso = args
    with sync_playwright() as p:
        navegador = abrir_navegador(p)
        pagina, total = abrir_escenas(navegador, escenas)
        for cuadro in range(proceso, round(total * FPS), PROCESOS):
            pagina.evaluate("t => seek(t)", cuadro / FPS)
            pagina.screenshot(path=f"{carpeta}/{cuadro:05d}.jpg", type="jpeg", quality=95)
        navegador.close()


def revisar_diseno(escenas) -> None:
    """Falla si algo se sale del cuadro o no alcanza a verse, en vez de publicarlo cortado."""
    with sync_playwright() as p:
        navegador = abrir_navegador(p)
        pagina, _ = abrir_escenas(navegador, escenas)
        malas = pagina.evaluate("() => review()")
        navegador.close()
    if malas:
        raise SystemExit("Problemas de diseño:\n" + "\n".join(malas))


def main(salida: str) -> None:
    escenas = preparar_escenas()
    revisar_diseno(escenas)
    with tempfile.TemporaryDirectory() as cuadros:
        contexto = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(PROCESOS, mp_context=contexto) as grupo:
            list(grupo.map(dibujar_parte, [(escenas, cuadros, n) for n in range(PROCESOS)]))
        orden = (
            f"ffmpeg -nostdin -y -v error -framerate {FPS} -i {cuadros}/%05d.jpg -c:v libx264"
            " -preset slow -crf 17 -tune animation -pix_fmt yuv420p -movflags +faststart"
        )
        subprocess.run([*orden.split(), salida], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
