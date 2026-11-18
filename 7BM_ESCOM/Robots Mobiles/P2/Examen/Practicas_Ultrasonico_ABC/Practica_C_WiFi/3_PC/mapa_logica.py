"""Mapeo de Mapa.cpp en Python: ray casting y evidencia con las mismas constantes."""
import math

import numpy as np

# Por defecto; mapa_wifi.py los toma de la linea N del UNO
MAPA_N = 20
CELDA_CM = 30.0
ROBOT_LARGO_CM = 22.5
ROBOT_ANCHO_CM = 20.0

EVID_MAX = 10
EVID_MIN = -10
EVID_RAYO_LIBRE = -1
EVID_ECO_OCUPADO = 3
EVID_ROBOT = -3
UMBRAL_OCUPADO = 3
UMBRAL_LIBRE = -1
RANGO_MAPA_CM = 200.0
DIST_MIN_CM_MAPA = 2.0
DIST_MAX_CM_MAPA = 300.0

#        N  E  S   O
DX = [0, 1, 0, -1]
DY = [1, 0, -1, 0]
NOMBRES_DIR = ["NORTE", "ESTE", "SUR", "OESTE"]
FLECHAS = "^>v<"


def dir_izquierda(d):
    return (d + 3) % 4


def dir_derecha(d):
    return (d + 1) % 4


def paso_obstaculo(distancia_cm, desde_centro_cm, celda_cm=CELDA_CM):
    """pasoObstaculo() del UNO."""
    paso = int(math.floor((distancia_cm + desde_centro_cm) / celda_cm + 0.5))
    return max(1, paso)


class Mapa:
    """Evidencia: 0 desconocido, <= -1 libre, >= 3 ocupado."""

    def __init__(self, n=MAPA_N, celda_cm=CELDA_CM, largo_cm=ROBOT_LARGO_CM, ancho_cm=ROBOT_ANCHO_CM):
        self.n = n
        self.celda_cm = celda_cm
        self.largo_cm = largo_cm
        self.ancho_cm = ancho_cm
        self.reiniciar()

    def reiniciar(self):
        self.evidencia = np.zeros((self.n, self.n), dtype=int)  # [y][x]
        self.visitas = np.zeros((self.n, self.n), dtype=int)
        self.trayectoria = []
        self.observaciones = 0

    def dentro(self, x, y):
        return 0 <= x < self.n and 0 <= y < self.n

    def _limitar(self, v):
        return max(EVID_MIN, min(EVID_MAX, v))

    def marcar_rayo(self, x, y, direccion, distancia, desde_centro):
        """marcarRayo() del UNO."""
        if distancia is None or distancia < DIST_MIN_CM_MAPA or distancia > DIST_MAX_CM_MAPA:
            return
        hay_eco = distancia <= RANGO_MAPA_CM
        pasos = paso_obstaculo(distancia if hay_eco else RANGO_MAPA_CM, desde_centro, self.celda_cm)
        for k in range(1, pasos):
            cx = x + DX[direccion] * k
            cy = y + DY[direccion] * k
            if not self.dentro(cx, cy):
                return
            self.evidencia[cy, cx] = self._limitar(self.evidencia[cy, cx] + EVID_RAYO_LIBRE)
        if hay_eco:
            ox = x + DX[direccion] * pasos
            oy = y + DY[direccion] * pasos
            if self.dentro(ox, oy):
                self.evidencia[oy, ox] = self._limitar(self.evidencia[oy, ox] + EVID_ECO_OCUPADO)

    def registrar_visita(self, x, y):
        if self.dentro(x, y):
            self.evidencia[y, x] = min(self.evidencia[y, x], EVID_ROBOT)
            self.visitas[y, x] += 1

    def procesar(self, x, y, d, frente, izquierda, derecha):
        """Tres rayos y la celda del robot."""
        self.marcar_rayo(x, y, d, frente, self.largo_cm / 2)
        self.marcar_rayo(x, y, dir_izquierda(d), izquierda, self.ancho_cm / 2)
        self.marcar_rayo(x, y, dir_derecha(d), derecha, self.ancho_cm / 2)
        self.registrar_visita(x, y)
        self.trayectoria.append((x, y))
        self.observaciones += 1

    def simbolo(self, v):
        if v >= UMBRAL_OCUPADO:
            return "#"
        if v <= UMBRAL_LIBRE:
            return "."
        return "?"

    def vista(self):
        """0 ocupado, 0.5 desconocido, 1 libre."""
        v = np.full(self.evidencia.shape, 0.5)
        v[self.evidencia <= UMBRAL_LIBRE] = 1.0
        v[self.evidencia >= UMBRAL_OCUPADO] = 0.0
        return v

    def texto(self, robot=None):
        """Como imprimirMapa() del UNO."""
        lineas = ["   " + "".join(str(x % 10) for x in range(self.n))]
        for y in range(self.n - 1, -1, -1):
            fila = []
            for x in range(self.n):
                if robot is not None and (x, y) == (robot[0], robot[1]):
                    fila.append(FLECHAS[robot[2]])
                else:
                    fila.append(self.simbolo(self.evidencia[y, x]))
            lineas.append(f"{y:2d} " + "".join(fila))
        return "\n".join(lineas)

    def filas(self):
        """Filas como las lineas M del UNO; filas[0] es y = 0."""
        return ["".join(self.simbolo(self.evidencia[y, x]) for x in range(self.n)) for y in range(self.n)]

    def contar(self):
        ocup = int((self.evidencia >= UMBRAL_OCUPADO).sum())
        libre = int((self.evidencia <= UMBRAL_LIBRE).sum())
        return libre, ocup, self.n * self.n - libre - ocup
