"""
Mapa de la practica (apunte pp. 40-43 y 47): ocupacion, semantica, navegacion y referencias.

Convenciones (apunte p. 41):
  - Celdas de 20 cm. Celda (c, f): c = columna (x, hacia el ESTE), f = fila (y, hacia el NORTE).
  - El centro de la celda (c, f) esta en (20c, 20f) cm; impacto() redondea xe/20, ye/20.
  - Rumbos E, N, O, S = 0, 90, 180, 270 grados (antihorario).
  - Arreglos numpy indexados [f, c] (fila, columna); al dibujar, origin="lower".

Ocupacion por VOTOS (como el -1/+3 de la P2, escalado x2): cada lectura valida
resta 2 en las celdas que el haz atraveso y suma 6 en la celda del impacto. Un
solo eco no borra una ocupacion fuerte (apunte p. 40).
Timeouts: nunca crean pared. Una observacion SIN ningun eco valido (todas las
rondas en timeout) da solo evidencia debil de libre (-1) en un tramo corto
(60 cm): hacen falta dos observaciones asi para declarar libre una celda. Un
timeout aislado no es "espacio libre confirmado".
La celda ocupada se toma 3 cm DETRAS de la superficie del eco (el reflector
esta detras del punto medido); asi una pared justo en el borde de una celda
cae en la celda de la pared y no en la del pasillo.
Estado: -1 desconocida, 0 libre, 1 ocupada.
"""

import csv
import json
import math
import os
from collections import deque

import numpy as np

CELDA_CM = 20.0
RUMBOS = {"E": 0.0, "N": 90.0, "O": 180.0, "S": 270.0}
IZQUIERDA_DE = {"E": "N", "N": "O", "O": "S", "S": "E"}
DERECHA_DE = {v: k for k, v in IZQUIERDA_DE.items()}
PASO = {"E": (1, 0), "N": (0, 1), "O": (-1, 0), "S": (0, -1)}

# (sx, sy, alfa): posicion del sensor respecto al centro del robot [cm] y angulo
# respecto al frente [grados]. Robot de 22.5 x 20 cm (Config.h de la P2).
SENSORES = {"F": (11.25, 0.0, 0.0), "I": (0.0, 10.0, 90.0), "D": (0.0, -10.0, -90.0)}


def impacto(X, Y, theta, sx, sy, alpha, d, celda=CELDA_CM):
    """Apunte p. 41. Coordenadas en cm, angulos en rad. Regresa (c, f) del impacto."""
    xs = X + sx * math.cos(theta) - sy * math.sin(theta)
    ys = Y + sx * math.sin(theta) + sy * math.cos(theta)
    xe = xs + d * math.cos(theta + alpha)
    ye = ys + d * math.sin(theta + alpha)
    return (round(xe / celda), round(ye / celda))


def posicion_sensor(X, Y, theta, sx, sy):
    return (X + sx * math.cos(theta) - sy * math.sin(theta),
            Y + sx * math.sin(theta) + sy * math.cos(theta))


def bresenham(c0, f0, c1, f1):
    """Celdas del segmento (c0,f0)-(c1,f1), ambos extremos incluidos."""
    celdas = []
    dc, df = abs(c1 - c0), -abs(f1 - f0)
    sc, sf = (1 if c0 < c1 else -1), (1 if f0 < f1 else -1)
    err = dc + df
    while True:
        celdas.append((c0, f0))
        if c0 == c1 and f0 == f1:
            return celdas
        e2 = 2 * err
        if e2 >= df:
            err += df
            c0 += sc
        if e2 <= dc:
            err += dc
            f0 += sf


class Mapa:
    def __init__(self, columnas=24, filas=16, voto_libre=-2, voto_ocupado=6, voto_timeout=-1, limite=20,
                 umbral_ocupada=4, umbral_libre=-2, rango_ocupado_cm=150.0, rango_libre_cm=120.0,
                 rango_timeout_cm=60.0, profundidad_cm=3.0, inflar_celdas=1):
        self.C, self.F = columnas, filas
        self.votos = np.zeros((filas, columnas), dtype=np.int16)
        self.tocada = np.zeros((filas, columnas), dtype=bool)
        self.visitada = np.zeros((filas, columnas), dtype=bool)
        self.descartada = np.zeros((filas, columnas), dtype=bool)   # frontera que no se pudo observar
        self.bloqueada = np.zeros((filas, columnas), dtype=bool)    # capa de navegacion: no se pudo entrar
        self.vl, self.vo, self.vt, self.lim = voto_libre, voto_ocupado, voto_timeout, limite
        self.umbral_ocupada, self.umbral_libre = umbral_ocupada, umbral_libre
        self.rango_ocupado, self.rango_libre = rango_ocupado_cm, rango_libre_cm
        self.rango_timeout, self.profundidad = rango_timeout_cm, profundidad_cm
        self.inflar = inflar_celdas
        self.objetos = []          # capa semantica (dicts con obj_id, clase, c, f, n_obs, estado, seq...)
        self.referencias = []      # anclas vistas: dicts id, c, f, ...
        self.ruta = []             # celdas visitadas en orden (c, f)
        self.inicio = None

    # ------------------------------------------------------------------ basicos
    def dentro(self, c, f):
        return 0 <= c < self.C and 0 <= f < self.F

    def _votar(self, c, f, v):
        if self.dentro(c, f) and not self.visitada[f, c]:
            self.votos[f, c] = max(-self.lim, min(self.lim, self.votos[f, c] + v))
            self.tocada[f, c] = True

    def estado(self):
        """Matriz -1/0/1 (desconocida/libre/ocupada)."""
        e = np.full((self.F, self.C), -1, dtype=np.int8)
        e[self.tocada & (self.votos <= self.umbral_libre)] = 0
        e[self.votos >= self.umbral_ocupada] = 1
        e[self.visitada] = 0
        return e

    def marcar_bloqueada(self, c, f):
        """Capa de NAVEGACION: el robot no pudo entrar a la celda (freno o roce).

        No se marca como ocupada (puede ser solo que el robot no cabe junto a una
        pared) ni se infla; solo deja de ser transitable.
        """
        if self.dentro(c, f):
            self.bloqueada[f, c] = True

    def marcar_visitada(self, c, f):
        if self.dentro(c, f):
            self.visitada[f, c] = True
            self.tocada[f, c] = True
            self.votos[f, c] = -self.lim
            if not self.ruta or self.ruta[-1] != (c, f):
                self.ruta.append((c, f))

    # ------------------------------------------------------------ integracion
    def integrar(self, X, Y, theta, sensor, z, valida):
        """Una lectura de un sensor desde la pose (X, Y [cm], theta [rad]).

        Regresa la celda del impacto marcada como ocupada, o None.
        """
        if not valida or not (z > 0):
            return None                       # timeout: ni pared ni libre
        sx, sy, alfa = SENSORES[sensor]
        alfa = math.radians(alfa)
        xs, ys = posicion_sensor(X, Y, theta, sx, sy)
        c0, f0 = round(xs / CELDA_CM), round(ys / CELDA_CM)
        hay_impacto = z <= self.rango_ocupado
        d_libre = min(z, self.rango_libre)
        c_lib, f_lib = impacto(X, Y, theta, sx, sy, alfa, d_libre)
        camino = bresenham(c0, f0, c_lib, f_lib)
        if hay_impacto:
            c_imp, f_imp = impacto(X, Y, theta, sx, sy, alfa, z + self.profundidad)
            # Libres: todo lo atravesado ANTES del impacto (nunca detras ni la celda del impacto)
            for (c, f) in camino:
                if (c, f) == (c_imp, f_imp):
                    break
                self._votar(c, f, self.vl)
            if self.dentro(c_imp, f_imp) and not self.visitada[f_imp, c_imp]:
                self._votar(c_imp, f_imp, self.vo)
                return (c_imp, f_imp)
            return None                       # fuera de la zona: no se inventa una pared
        for (c, f) in camino:
            self._votar(c, f, self.vl)
        return None

    def integrar_sin_eco(self, X, Y, theta, sensor):
        """Observacion completa sin ningun eco valido: libre DEBIL en un tramo corto."""
        sx, sy, alfa = SENSORES[sensor]
        alfa = math.radians(alfa)
        xs, ys = posicion_sensor(X, Y, theta, sx, sy)
        c0, f0 = round(xs / CELDA_CM), round(ys / CELDA_CM)
        c1, f1 = impacto(X, Y, theta, sx, sy, alfa, self.rango_timeout)
        for (c, f) in bresenham(c0, f0, c1, f1):
            self._votar(c, f, self.vt)

    # ------------------------------------------------------------ planificacion
    def transitable(self, inflar=None):
        """Capa inflada para planificar (no se usa en el mapa final)."""
        e = self.estado()
        ocup = e == 1
        inflado = ocup.copy()
        r = self.inflar if inflar is None else inflar
        if r > 0:
            for df in range(-r, r + 1):
                for dc in range(-r, r + 1):
                    desp = np.zeros_like(ocup)
                    fs = slice(max(0, df), self.F + min(0, df))
                    fd = slice(max(0, -df), self.F + min(0, -df))
                    cs = slice(max(0, dc), self.C + min(0, dc))
                    cd = slice(max(0, -dc), self.C + min(0, -dc))
                    desp[fs, cs] = ocup[fd, cd]
                    inflado |= desp
        return (e == 0) & ~inflado & ~self.bloqueada

    def bfs(self, origen, libres=None, inflar=None):
        """Distancias (en pasos) desde origen por celdas transitables (4 vecinos)."""
        if libres is None:
            libres = self.transitable(inflar)
        libres = libres.copy()
        oc, of = origen
        # Salida de la zona inflada: si el robot quedo junto a una pared, sus vecinas
        # estan infladas. Se permite cruzar celdas LIBRES infladas solo mientras se
        # sale de esa zona (desde el robot o desde otra celda inflada), nunca para
        # volver a entrar desde espacio holgado.
        escape = (self.estado() == 0) & ~self.bloqueada
        libres[of, oc] = True                 # la celda del robot siempre es transitable
        holgada = libres.copy()
        holgada[of, oc] = False
        dist = np.full((self.F, self.C), -1, dtype=np.int32)
        padre = {}
        dist[of, oc] = 0
        q = deque([origen])
        while q:
            c, f = q.popleft()
            for dc, df in PASO.values():
                n = (c + dc, f + df)
                if not self.dentro(*n) or dist[n[1], n[0]] >= 0:
                    continue
                puede = libres[n[1], n[0]] or (escape[n[1], n[0]] and not holgada[f, c])
                if puede:
                    dist[n[1], n[0]] = dist[f, c] + 1
                    padre[n] = (c, f)
                    q.append(n)
        return dist, padre

    def fronteras(self, origen, inflar=None):
        """Celdas libres ALCANZABLES junto a una desconocida (apunte p. 43)."""
        libres = self.transitable(inflar)
        dist, _ = self.bfs(origen, libres)
        e = self.estado()
        out = []
        for f in range(self.F):
            for c in range(self.C):
                if dist[f, c] < 0 or self.descartada[f, c]:
                    continue
                if any(self.dentro(c + dc, f + df) and e[f + df, c + dc] == -1 for dc, df in PASO.values()):
                    out.append((c, f))
        return out, dist

    def ruta_a(self, origen, destino, inflar=None):
        dist, padre = self.bfs(origen, inflar=inflar)
        if dist[destino[1], destino[0]] < 0:
            return None
        camino = [destino]
        while camino[-1] != origen:
            camino.append(padre[camino[-1]])
        return camino[::-1]

    # ------------------------------------------------------------ semantica
    def buscar_mismo(self, clase, c, f):
        """Apunte p. 35: misma clase en una celda vecina; None si no hay o es ambiguo.

        El apunte da como ejemplo radio Manhattan 1; aqui se usan tambien las diagonales
        (Chebyshev 1): el eco de un objeto de 26 cm cae a veces en la celda diagonal.
        """
        cand = [o for o in self.objetos if o["clase"] == clase and max(abs(o["c"] - c), abs(o["f"] - f)) <= 1]
        return cand[0] if len(cand) == 1 else None

    def registrar_objeto(self, clase, c, f, conf, seq, pose):
        o = self.buscar_mismo(clase, c, f)
        if o is None:
            o = dict(obj_id="O%02d" % (len(self.objetos) + 1), clase=clase, c=c, f=f, conf_modelo=conf,
                     n_obs=0, seq=seq, pose=pose, estado="pendiente")
            self.objetos.append(o)
        o["n_obs"] += 1
        o["conf_modelo"] = max(o["conf_modelo"], conf)
        # Confirmado solo si ademas hay ocupacion observada en (o junto a) su celda
        e = self.estado()
        vecinas = [(o["c"] + dc, o["f"] + df) for dc in (-1, 0, 1) for df in (-1, 0, 1)]
        if any(self.dentro(cc, ff) and e[ff, cc] == 1 for cc, ff in vecinas):
            o["estado"] = "confirmado"
        return o

    # ------------------------------------------------------------ exportacion
    def exportar(self, carpeta, nombre="mapa", titulo=None, verdad=None):
        """PNG + CSV de ocupacion + JSON/CSV de objetos (apunte p. 47).

        'verdad' (opcional, solo simulador/evaluacion) dibuja el contorno real.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        os.makedirs(carpeta, exist_ok=True)
        a = self.estado()
        cmap = ListedColormap(["#D9E0E4", "#DFF0E5", "#15344B"])
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(a, origin="lower", cmap=cmap, vmin=-1, vmax=1)
        if verdad is not None:
            ax.contour(verdad, levels=[0.5], colors="#C0392B", linewidths=0.8, origin="lower")
        if self.ruta:
            x, y = zip(*self.ruta)
            ax.plot(x, y, color="#087D89", linewidth=1.5)
        if self.inicio:
            ax.plot(*self.inicio, marker="s", color="#087D89", ms=10)
            ax.annotate("inicio", self.inicio, xytext=(4, -12), textcoords="offset points", fontsize=8)
        for r in self.referencias:
            if "c" not in r:
                continue                          # vista sin ubicar (aun sin ficha de anclas)
            ax.plot(r["c"], r["f"], marker="*", color="#7c3aed", ms=13)
            ax.annotate(r["id"], (r["c"], r["f"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        for o in self.objetos:
            color = "#C56A24" if o["estado"] == "confirmado" else "#E8B27A"
            ax.scatter(o["c"], o["f"], c=color, s=70, zorder=3, edgecolors="k", linewidths=0.5)
            ax.annotate("%s (%d,%d)" % (o["clase"], o["c"], o["f"]), (o["c"], o["f"]),
                        xytext=(4, 5), textcoords="offset points", fontsize=8)
        ax.set(xlabel="Columna (20 cm/celda)", ylabel="Fila (20 cm/celda)", aspect="equal")
        ax.set_xticks(range(0, self.C, 2))
        ax.set_yticks(range(0, self.F, 2))
        leyenda = [Patch(color="#D9E0E4", label="desconocida"), Patch(color="#DFF0E5", label="libre"),
                   Patch(color="#15344B", label="ocupada"), Patch(color="#C56A24", label="objeto confirmado"),
                   Patch(color="#087D89", label="recorrido")]
        if verdad is not None:
            leyenda.append(Patch(color="#C0392B", label="contorno real (evaluación)"))
        ax.legend(handles=leyenda, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
        if titulo:
            ax.set_title(titulo)
        fig.savefig(os.path.join(carpeta, nombre + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
        np.savetxt(os.path.join(carpeta, "ocupacion.csv"), a, fmt="%d", delimiter=",")
        with open(os.path.join(carpeta, "objetos.json"), "w", encoding="utf-8") as fh:
            json.dump(self.objetos, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(carpeta, "objetos.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["obj_id", "clase", "c", "f", "n_obs", "estado", "seq"])
            for o in self.objetos:
                w.writerow([o["obj_id"], o["clase"], o["c"], o["f"], o["n_obs"], o["estado"], o["seq"]])
