"""Material de la asignatura.

Modelos de EA1: autocodificador variacional (IL1.2, IL1.3) y red
completamente convolucional de segmentación (IL2.2).

ESTE ARCHIVO ES UN ESQUELETO. Las partes marcadas «TODO» las construyes tú:
son justamente lo que evalúan IL1.2 e IL2.2. Mientras no las completes,
`scripts/probar_humo.py` te dirá qué falta y ninguna corrida avanza.

Lo que sí está fijo es la INTERFAZ, porque `entrenar.py` la usa tal cual:

    VAE(latente)                        atributos `latente` y `decodificador`
      .codificar(x)   -> (mu, logvar)   x: (N, 1, 28, 28) en [0, 1]; mu, logvar: (N, latente)
      .reparametrizar(mu, logvar) -> z  (N, latente)
      .forward(x)     -> (logits, mu, logvar)   logits: (N, 1, 28, 28), sin sigmoide
      .decodificador(z) -> logits       (N, 1, 28, 28)
    perdida_vae(logits, x, mu, logvar, beta_kl) -> (reconstruccion, kl)   escalares, por imagen
    FCN(clases, base)
      .forward(x)     -> logits         x: (N, 3, H, W); logits: (N, clases, H, W), mismo H y W

Las arquitecturas son tuyas: profundidad, canales, sobremuestreo y pérdida se
deciden y se registran en la bitácora (la guía de laboratorio 1 y la 3 dan
el punto de partida).
"""

from __future__ import annotations

import torch
from torch import nn


class VAE(nn.Module):
    """Autocodificador variacional convolucional para imágenes 1x28x28.

    El codificador entrega la media `mu` y el LOGARITMO DE LA VARIANZA
    `logvar` de q(z|x), con z ∈ ℝ^latente. La reparametrización es
    z = mu + exp(logvar/2)·ε, con ε ~ N(0, I).

    Error frecuente que conviene evitar: tratar la salida como desviación
    estándar (z = mu + salida·ε). Entrena igual, sin error, y produce
    muestras ruidosas.
    """

    def __init__(self, latente: int = 16) -> None:
        super().__init__()
        self.latente = latente
        # TODO (IL1.2): define
        #   self.codificador   imagen (N, 1, 28, 28) -> rasgos (N, k)
        #   self.a_mu, self.a_logvar   dos capas lineales k -> latente
        #   self.decodificador z (N, latente) -> logits (N, 1, 28, 28), SIN sigmoide al final
        #     (la pérdida usa binary_cross_entropy_with_logits; `muestrear` aplica la sigmoide)
        raise NotImplementedError("TODO: construye el codificador y el decodificador del VAE (src/tly1104/modelos.py)")

    def codificar(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (N, 1, 28, 28) -> (mu, logvar), cada uno (N, latente)."""
        # TODO (IL1.2)
        raise NotImplementedError("TODO: VAE.codificar")

    @staticmethod
    def reparametrizar(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """z = mu + exp(logvar/2)·ε, con ε ~ N(0, I): saca el azar del grafo y deja derivar respecto de mu y logvar."""
        # TODO (IL1.2)
        raise NotImplementedError("TODO: VAE.reparametrizar")

    def forward(self, x: torch.Tensor):
        """x -> (logits de la reconstrucción, mu, logvar)."""
        # TODO (IL1.2): codificar, reparametrizar y decodificar
        raise NotImplementedError("TODO: VAE.forward")

    @torch.no_grad()
    def muestrear(self, n: int, dispositivo: torch.device | str = "cpu") -> torch.Tensor:
        z = torch.randn(n, self.latente, device=dispositivo)
        return torch.sigmoid(self.decodificador(z))


def perdida_vae(logits, x, mu, logvar, beta_kl: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Los DOS términos del ELBO por separado, promediados POR IMAGEN: (reconstrucción, beta_kl · KL).

    - Reconstrucción: entropía cruzada binaria entre `x` y la reconstrucción (a partir de los
      logits), sumada sobre los píxeles y dividida por el número de imágenes.
    - KL de N(mu, exp(logvar)) contra N(0, I): −½ Σ (1 + logvar − mu² − exp(logvar)), también
      por imagen.

    Se devuelven separados porque la bitácora los registra separados: es lo que permite ver qué
    hace el término KL (IL1.1) y apagarlo (beta_kl = 0)."""
    # TODO (IL1.2)
    raise NotImplementedError("TODO: perdida_vae (reconstrucción y KL por imagen)")


def _doble_conv(entrada: int, salida: int) -> nn.Sequential:
    """Bloque de apoyo: dos convoluciones 3×3 con normalización por lotes y ReLU (conserva H y W)."""
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(),
        nn.Conv2d(salida, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(),
    )


class FCN(nn.Module):
    """FCN de segmentación con cuello de botella y conexiones de salto (IL2.2).

    Recibe imágenes RGB (N, 3, H, W), con H y W múltiplos de la reducción total, y devuelve
    logits (N, clases, H, W). La guía de laboratorio 3 propone partir de tres resoluciones
    (H, H/2, H/4) y `base` canales en la primera; lo que decidas va a la bitácora.
    """

    def __init__(self, clases: int = 6, base: int = 16) -> None:
        super().__init__()
        # TODO (IL2.2): codificador que reduce la resolución, cuello de botella, decodificador que
        # la recupera (convolución transpuesta o interpolación) con conexiones de salto, y una
        # convolución 1×1 final a `clases` canales. `_doble_conv` te sirve de bloque.
        raise NotImplementedError("TODO: construye la FCN (src/tly1104/modelos.py)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, 3, H, W) -> logits (N, clases, H, W)."""
        # TODO (IL2.2)
        raise NotImplementedError("TODO: FCN.forward")
