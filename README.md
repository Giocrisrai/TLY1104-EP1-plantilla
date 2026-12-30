Material de la asignatura.

# TLY1104 · EA1 — Repositorio plantilla (VAE y FCN)

> **English summary.** Repository template for the first assignment of an advanced machine learning course (TLY1104) at Duoc UC. It provides a traceable training script that can resume a run and reproduce it, the grading metrics (PSNR and IoU) and data loading. Students build the two models themselves: a variational autoencoder and a segmentation network. The rest of this document is in Spanish.
>
> **[Watch the explainer video](https://giocrisrai.github.io/TLY1104-EP1-plantilla/)** (90 seconds, in English, no sound).

Repositorio plantilla de GitHub para la Experiencia de Aprendizaje 1 y la EP1 de
Técnicas avanzadas de Machine Learning II. Trae el script de entrenamiento con corrida trazable,
las métricas de la pauta y la carga de datos. **Los modelos los construyes tú**: `src/tly1104/modelos.py`
es un esqueleto con «TODO» (el VAE, su pérdida y la FCN) y lo que decides va a tu bitácora.

## Estructura

```
configs/            vae.json y fcn.json: toda corrida sale de una configuración
src/tly1104/
  datos.py          carga del conjunto del VAE (.npz) y del de segmentación (carpetas PNG)
  modelos.py        ESQUELETO a completar: VAE con reparametrización sobre logvar, su pérdida y la FCN
  metricas.py       PSNR e IoU por clase con la definición de la pauta
  entrenar.py       entrenamiento con checkpoint, reanudación y registro por época
scripts/
  probar_humo.py    comprueba en CPU, en menos de un minuto, que todo corre y reanuda igual
  barrido_latente.sh  barrido de dimensión latente (IL1.3)
bitacora/BITACORA.md  una fila por corrida (se versiona)
datos/              los conjuntos de la evaluación (NO se versionan; ver datos/LEEME.md)
runs/               una carpeta por corrida (NO se versiona)
video/              genera el video de presentación del curso; en tu copia puedes borrarla
```

## Cómo se usa

**Tu repositorio.** En la página de esta plantilla en GitHub
(<https://github.com/Giocrisrai/TLY1104-EP1-plantilla>), pulsa *Use this template → Create a
new repository*, déjalo **privado** y agrega a tu docente como colaborador (*Settings →
Collaborators*). En el AVA entregas el enlace a tu commit final. Necesitas una cuenta de GitHub
(es gratuita).

```bash
pip install -r requirements.txt
pip freeze > bitacora/entorno.txt                               # versiones exactas, se versiona con la bitácora
python scripts/probar_humo.py                                   # 1. ¿qué falta? (lista los TODO de modelos.py)
# ... completa src/tly1104/modelos.py ...
python scripts/probar_humo.py                                   # 2. ¿anda? (VAE y FCN entrenan y reanudan igual)

PYTHONPATH=src python -m tly1104.entrenar --config configs/vae.json --nombre vae_base
PYTHONPATH=src python -m tly1104.entrenar --reanudar runs/vae_base --epocas 40   # sigue donde quedó
PYTHONPATH=src python -m tly1104.entrenar --config configs/vae.json --beta-kl 0 --nombre vae_sin_kl
PYTHONPATH=src python -m tly1104.entrenar --config configs/fcn.json --nombre fcn_base
```

En la estación GPU del TAITE 9 el script usa CUDA solo si está disponible. Si `tensorboard` está
instalado, `tensorboard --logdir runs` muestra las curvas; si no, todo queda en
`runs/<corrida>/metricas.csv`.

## Lo que el script deja y por qué importa en la EP1

- `config.json`: con qué se lanzó exactamente la corrida.
- `metricas.csv`: el VAE registra **por separado** la pérdida de reconstrucción y la KL (IL1.1 e
  IL1.2); la FCN registra el **IoU por clase**, no solo el promedio (IL2.2).
- `checkpoint.pt`: modelo, optimizador, época y estado de los generadores aleatorios. Reanudar
  desde ahí reproduce la corrida (lo comprueba `probar_humo.py`). Un número que no sabes
  reproducir no acredita IL1.2.
- `mejor.pt`: el modelo de la mejor época de validación.

## Definiciones de la pauta

- **PSNR** = 10·log10(1/ECM), ECM sobre todos los píxeles de validación, imágenes en [0, 1].
- **IoU** por clase acumulado sobre todos los píxeles de validación; IoU medio = media simple.

## Licencias

- Material (texto, configuraciones, documentación): [CC BY-NC-SA 4.0](LICENSE).
- Código (`src/`, `scripts/`): [MIT](LICENSE-CODE).
- Datos: no se versionan; cada conjunto conserva su licencia original (ver [`datos/LEEME.md`](datos/LEEME.md)).
