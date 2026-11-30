"""
Filtros de la practica en Python, identicos a los del UNO (RobotESCOM 1.1).

- KalmanEscalar: persistencia A = 1, H = 1 (apunte pp. 9-15). Mismo codigo que
  Librerias/RobotESCOM/src/RobotKalmanEscalar.h.
- FiltroMedia: media movil de las ultimas N lecturas validas.
- KalmanPixel: el mismo escalar aplicado al centro horizontal de una caja YOLO
  (apunte p. 30); paso(None) = solo prediccion.

Se usan para procesar fuera de linea las bitacoras (comparar_filtros.py) y,
mas adelante, en vision.py.
"""

import math


class KalmanEscalar:
    def __init__(self, Q=1.0, R=4.0):
        self.x_est, self.P_est = 0.0, 4.0
        self.Q, self.R = 1.0, 4.0
        self.K, self.innov = 0.0, 0.0
        self.listo = False
        if not self.configurar(Q, R):
            raise ValueError("Se requiere R > 0 y Q >= 0")

    def configurar(self, Q, R):
        if not (R > 0 and Q >= 0 and math.isfinite(Q) and math.isfinite(R)):
            return False
        self.Q, self.R = float(Q), float(R)
        return True

    def reiniciar(self):
        self.listo = False
        self.K = self.innov = 0.0

    def iniciar_con(self, x0, P0):
        self.x_est, self.P_est = float(x0), float(P0)
        self.K = self.innov = 0.0
        self.listo = True

    def paso(self, z, valida=True):
        """Una llamada por periodo del sensor. True si incorporo la medicion."""
        if not self.listo:
            if not valida:
                return False
            self.x_est, self.P_est = float(z), self.R
            self.K = self.innov = 0.0
            self.listo = True
            return True
        x_pred = self.x_est
        P_pred = self.P_est + self.Q
        if not valida:
            self.x_est, self.P_est = x_pred, P_pred
            self.K = self.innov = 0.0
            return False
        self.K = P_pred / (P_pred + self.R)
        self.innov = z - x_pred
        self.x_est = x_pred + self.K * self.innov
        self.P_est = (1.0 - self.K) * P_pred
        return True


class FiltroMedia:
    def __init__(self, n=5):
        self.n = max(1, int(n))
        self.v = []

    def reiniciar(self):
        self.v = []

    def agregar(self, z, valida=True):
        if not valida:
            return False
        self.v.append(float(z))
        if len(self.v) > self.n:
            self.v.pop(0)
        return True

    @property
    def lista(self):
        return bool(self.v)

    @property
    def valor(self):
        return sum(self.v) / len(self.v) if self.v else float("nan")


class KalmanPixel(KalmanEscalar):
    """Centro horizontal [px] de UNA pista (un ID). Reiniciar al cambiar de objetivo."""

    def __init__(self, z0=None, Q=9.0, R=16.0):
        super().__init__(Q, R)
        if z0 is not None:
            self.paso(z0, True)

    def paso(self, z=None, valida=None):
        if valida is None:
            valida = z is not None
        super().paso(0.0 if z is None else z, valida)
        return self.x_est


if __name__ == "__main__":
    # Ejemplo numerico del apunte (pp. 12-13)
    k = KalmanEscalar(1, 4)
    k.iniciar_con(20, 4)
    for z in (24, 18):
        k.paso(z)
        print("z=%5.1f  K=%.4f  x=%.2f  P=%.2f" % (z, k.K, k.x_est, k.P_est))
