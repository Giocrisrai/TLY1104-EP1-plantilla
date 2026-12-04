Material de la asignatura.

Aquí van los datos, que NO se versionan (ver `.gitignore`):

- `datos/vae/<archivo>.npz` con `x_entrenamiento` y `x_validacion` (uint8, N×28×28). En la EP1:
  el que deja `obtener_imagenes_evaluacion.py` (Anexo 1 de la EP1).
- `datos/segmentacion/` con `entrenamiento/` y `validacion/`, cada una con `imagenes/` y
  `mascaras/` (PNG). En la EP1: el que deja `generar_parcelas.py` (Anexo 2 de la EP1).

Sin datos, todo corre con `--datos-sinteticos` (solo para probar que el código anda).
